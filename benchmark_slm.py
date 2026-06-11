# benchmark_slm.py
# Tests ALL SLMs on 5 interview tasks and measures speed + quality
# Run with: python benchmark_slm.py
#
# FIXES applied vs previous version:
#   1. Separator changed from [#!@!#] to ||| (simpler, models remember it better)
#   2. System prompt simplified to 3 core rules (fewer rules = better compliance)
#   3. qwen3 fix: /no_think appended to each user message (internal qwen3 command)
#   4. llama3.2 fix: explicit "no hashtags" instruction added
#   5. Added SEPARATOR constant so you can change it in one place

import time
import csv
import os
import argparse
from datetime import datetime
from openai import OpenAI

# ── Command-line options ─────────────────────────────────────────────────────
# Examples:
#   python benchmark_slm.py                      → all models, file tagged "all"
#   python benchmark_slm.py --only gemma3:1b     → only gemma3:1b
#   python benchmark_slm.py --label server       → tag this run "server"
_parser = argparse.ArgumentParser(description="Benchmark SLMs on interview tasks.")
_parser.add_argument("--only", default=None,
                     help="Run only this one model (e.g. gemma3:1b). Omit to run the full list.")
_parser.add_argument("--label", default="",
                     help="Optional tag added to the output filename (e.g. 'local' or 'server').")
ARGS, _ = _parser.parse_known_args()

# ── Ollama client (OpenAI-compatible) ──────────────────────────────────────
client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

# ── Separator token ─────────────────────────────────────────────────────────
# Changed from [#!@!#] to ||| — simpler string, small models remember it better.
# If you want to keep [#!@!#] for compatibility with baseline_main.py,
# change this back and also update llm_module_ollama.py to match.
SEPARATOR = "|||"

# ── Models to test ─────────────────────────────────────────────────────────
# Local models (your laptop):
MODELS_LOCAL = [
    "phi4-mini",
    "qwen3:4b",
    "gemma3:4b",
    "gemma3:1b",   # the model actually deployed at runtime — benchmark it too,
                   # so the 4b→1b quality/latency trade-off is documented (RQ1)
    "llama3.2",
    "phi3:mini",
]

# University server models (uncomment when running on server):
MODELS_SERVER = [
    # "mistral:7b",
    # "llama3.1:8b",
    # "qwen2.5:7b",
    # "gemma3:12b",
]

# ← Change this to MODELS_SERVER when running on university server
MODELS = MODELS_LOCAL

# --only overrides the list so you can benchmark a single model without
# re-running (or overwriting) the others.
if ARGS.only:
    MODELS = [ARGS.only]

# ── System prompt ──────────────────────────────────────────────────────────
# Simplified to 3 rules — small models fail when given too many rules at once.
SYSTEM_PROMPT = f"""You are a professional job interviewer at DataTech Berlin for a Junior Data Scientist role.

RULES (follow exactly):
- Ask EXACTLY ONE question per reply. Never two.
- Keep reply under 35 words total.
- End every sentence with {SEPARATOR} (example: "Great to meet you! {SEPARATOR} Can you tell me about your data science background? {SEPARATOR}")
- Do NOT use hashtags, bullet points, or lists.
- Be warm and natural."""

# ── 5 interview task prompts ───────────────────────────────────────────────
TASKS = [
    {
        "id": "warmup",
        "label": "Warm-up question",
        "user_msg": "Hi, I am ready for the interview."
    },
    {
        "id": "star_probe",
        "label": "STAR behavioral probing",
        "user_msg": "I built a machine learning model for a university project with a team of four people."
    },
    {
        "id": "weak_answer",
        "label": "Handling a weak answer",
        "user_msg": "I don't really have experience with machine learning or model evaluation."
    },
    {
        "id": "feedback",
        "label": "Giving feedback",
        "user_msg": "That is all I have to say about my data science experience."
    },
    {
        "id": "instruction_follow",
        "label": "Instruction following",
        "user_msg": "Can you ask me something about data visualization?"
    },
]

# ── Helper: fix user message for qwen3 (internal /no_think command) ─────────
def build_user_msg(model: str, raw_msg: str) -> str:
    """Append /no_think for qwen3 models to disable silent thinking mode."""
    if "qwen3" in model.lower():
        return raw_msg + " /no_think"
    return raw_msg

# ── Run benchmark ───────────────────────────────────────────────────────────
results = []
total_models = len(MODELS)

for model_idx, model in enumerate(MODELS, 1):
    print(f"\n{'='*60}")
    print(f"[{model_idx}/{total_models}] Testing model: {model}")
    print(f"{'='*60}")

    for task in TASKS:
        user_msg = build_user_msg(model, task["user_msg"])

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg}
        ]

        first_token_time = None
        full_response    = ""
        error            = None

        try:
            start_ms = time.time() * 1000
            stream = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=250,
                temperature=0.5,
                stream=True,
            )
            for chunk in stream:
                piece = chunk.choices[0].delta.content or ""
                if piece:
                    if first_token_time is None:
                        first_token_time = (time.time() * 1000) - start_ms
                    full_response += piece
            total_time = (time.time() * 1000) - start_ms

        except Exception as e:
            error            = str(e)
            first_token_time = -1
            total_time       = -1
            full_response    = ""

        # Check separator compliance automatically
        sep_used = SEPARATOR in full_response
        word_count = len(full_response.split()) if full_response else 0

        row = {
            "model":                  model,
            "task_id":                task["id"],
            "task_label":             task["label"],
            "first_token_ms":         round(first_token_time, 1) if first_token_time and first_token_time > 0 else -1,
            "total_ms":               round(total_time, 1),
            "word_count":             word_count,
            "separator_found":        "YES" if sep_used else "NO",
            "response":               full_response.strip(),
            "error":                  error or "",
            # Fill these manually after reading responses:
            "coherence_1_5":          "",
            "instruction_follow_1_5": "",
            "notes":                  "",
        }
        results.append(row)

        status = "✓" if not error and full_response else "✗"
        print(f"\n  [{status}] {task['label']}")
        print(f"      First token : {row['first_token_ms']} ms")
        print(f"      Total time  : {row['total_ms']} ms")
        print(f"      Words       : {word_count}  |  Separator found: {'YES' if sep_used else 'NO ← MISSING'}")
        if error:
            print(f"      ERROR       : {error}")
        else:
            print(f"      Response    : {full_response.strip()[:200]}")

# ── Save all results to a timestamped CSV (never overwrites prior runs) ──────
# Each run writes a new file inside ./benchmark_results/ so you can keep the
# local run, the server run, single-model runs, etc. side by side.
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)

_stamp      = datetime.now().strftime("%Y%m%d_%H%M%S")
_models_tag = ARGS.only.replace(":", "-") if ARGS.only else "all"
_label_tag  = f"_{ARGS.label}" if ARGS.label else ""
output_file = os.path.join(OUTPUT_DIR, f"benchmark_{_models_tag}{_label_tag}_{_stamp}.csv")

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

# ── Print summary table ─────────────────────────────────────────────────────
print(f"\n\n{'='*60}")
print("SUMMARY")
print(f"{'='*60}")
print(f"{'Model':<15} {'1st Token':>10} {'Total':>10} {'Sep OK':>7} {'Words':>7} {'Failed':>7}")
print("-" * 60)

for model in MODELS:
    model_rows  = [r for r in results if r["model"] == model]
    non_warmup  = [r for r in model_rows if r["task_id"] != "warmup"]
    valid_ft    = [r["first_token_ms"] for r in non_warmup if r["first_token_ms"] > 0]
    valid_tot   = [r["total_ms"]       for r in non_warmup if r["total_ms"]       > 0]
    sep_ok      = sum(1 for r in model_rows if r["separator_found"] == "YES")
    avg_words   = sum(r["word_count"]  for r in non_warmup if r["word_count"] > 0)
    failed      = sum(1 for r in model_rows if r["error"] or not r["response"])
    avg_ft_str  = f"{sum(valid_ft)/len(valid_ft):.0f}ms"    if valid_ft  else "N/A"
    avg_tot_str = f"{sum(valid_tot)/len(valid_tot):.0f}ms"  if valid_tot else "N/A"
    avg_wc_str  = f"{avg_words//len(non_warmup)}"           if non_warmup else "N/A"
    print(f"{model:<15} {avg_ft_str:>10} {avg_tot_str:>10} {sep_ok:>4}/5 {avg_wc_str:>7} {failed:>7}")

print(f"\n✅ Results saved to: {output_file}")
print(f"\nReminder: separator used in this run = '{SEPARATOR}'")
print("If you change SEPARATOR, also update llm_module_ollama.py to match.")
