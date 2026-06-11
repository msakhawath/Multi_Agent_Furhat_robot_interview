# =============================================================
# llm_module_ollama.py — Drop-in replacement for llm_module.py
# Uses a LOCAL Ollama model instead of OpenAI's cloud API.
#
# HOW TO USE:
#   In baseline_main.py, change:
#       import llm_module as LLM
#   to:
#       import llm_module_ollama as LLM
#
# Set your chosen model below in OLLAMA_MODEL.
# Everything else (streaming, PreparedReply, cancellation) is identical.
# =============================================================

from __future__ import annotations
from typing import List, Dict, Tuple, Generator, Optional
import time, threading
from queue import Queue, Empty

from openai import OpenAI  # Ollama uses the same OpenAI-compatible interface

import config
from config import gpt_system_prompt, SEPARATOR

# ─── Ollama settings ──────────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434/v1"
OLLAMA_API_KEY  = "ollama"          # Ollama doesn't need a real key

# Must match the multi-agent runtime model (multi_agent/agents.py MODEL)
# so the baseline vs multi-agent study compares architecture, not model.
OLLAMA_MODEL    = "gemma3:1b"       # local Ollama model, same as multi-agent

# ─── Separator (same logic as llm_module.py) ──────────────────
SEP = (SEPARATOR or "").strip()
if not SEP:
    SEP = " <|sep|> "

# ─── Baseline system prompt ───────────────────────────────────
# The full config.gpt_system_prompt is ~500 tokens (rules + job description +
# company info + topic list). gemma3:1b must re-process that entire prompt on
# CPU every single turn, which pushed baseline response time to ~55 s.
# This lean prompt keeps the baseline a single monolithic LLM interviewer
# (no agents, no rule-based topic structure, no safety gate — exactly the
# control condition) while cutting prompt-processing time dramatically. It is
# also a more faithful "unstructured baseline" than the topic-laden version.
# To restore the verbose config prompt, set USE_FULL_PROMPT = True.
USE_FULL_PROMPT = False
BASELINE_SYSTEM_PROMPT = (
    "You are a friendly job interviewer at DataTech Berlin interviewing a "
    "candidate for a Junior Data Scientist position. Ask exactly ONE relevant "
    "interview question per turn. Keep each reply to one short sentence. "
    f"End every sentence with {SEP}. Be warm and natural. "
    "Do not use lists, bullet points, or hashtags."
)

# ─── Token budget helpers (identical to llm_module.py) ────────
def _rough_token_count(text: str) -> int:
    return max(1, len(text) // 4) if text else 0

def _estimate_tokens_in_messages(msgs: List[Dict[str, str]]) -> int:
    return sum(_rough_token_count(m.get("content", "")) for m in msgs)

def _trim_history_to_budget(messages: List[Dict[str, str]], max_total_tokens: int) -> List[Dict[str, str]]:
    if _estimate_tokens_in_messages(messages) <= max_total_tokens:
        return messages
    sys_msgs = [m for m in messages if m.get("role") == "system"]
    sys_msg  = sys_msgs[0] if sys_msgs else None
    rest     = [m for m in messages if m.get("role") != "system"]
    kept     = ([sys_msg] if sys_msg else []) + rest[-40:]
    head     = 1 if sys_msg else 0
    while len(kept) > head and _estimate_tokens_in_messages(kept) > max_total_tokens:
        kept.pop(head)
    return kept

# ─── Build messages (identical to llm_module.py) ──────────────
def build_messages(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    msgs: List[Dict[str, str]] = []
    sys_prompt = gpt_system_prompt if USE_FULL_PROMPT else BASELINE_SYSTEM_PROMPT
    if sys_prompt:
        msgs.append({"role": "system", "content": sys_prompt})
    msgs.extend(history or [])
    msgs.append({
        "role": "system",
        "content": f"Append the exact delimiter {SEP} after EVERY sentence or question. Keep replies concise (1–2 sentences).",
    })
    return msgs

# ─── Helpers (identical to llm_module.py) ─────────────────────
def _strip_balanced_quotes(s: str) -> str:
    if not s:
        return s
    pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]
    for lq, rq in pairs:
        if s.startswith(lq) and s.endswith(rq) and len(s) >= 2:
            return s[1:-1].strip()
    return s

def _split_on_sep(buf: str, sep: str):
    start = 0
    nsep  = len(sep)
    while True:
        i = buf.find(sep, start)
        if i == -1:
            break
        start = i + nsep
    return start

# ─── Main streaming function ───────────────────────────────────
def llm_stream(
    history: List[Dict[str, str]],
    cancel_event: Optional[threading.Event] = None,
) -> Generator[Tuple[str, bool], None, None]:
    """
    Stream the assistant reply from local Ollama, split by SEP.
    Yields (chunk, is_last) — identical interface to llm_module.py.
    """
    model_name    = OLLAMA_MODEL
    temperature   = float(getattr(config, "OPENAI_TEMPERATURE", 0.5))
    # Caps for the LOCAL CPU model. Interview replies are 1–2 short sentences,
    # so a 350-token budget and 8000-token context only make gemma3:1b
    # re-process a huge prompt every turn on CPU. Capping these cuts per-turn
    # latency sharply without changing the baseline's single-LLM design.
    max_tokens    = min(int(getattr(config, "OPENAI_MAX_TOKENS", 350)), 128)
    prompt_budget = min(int(getattr(config, "LLM_PROMPT_BUDGET_TOKENS", 4096)), 1500)

    msgs   = build_messages(history or [])
    msgs   = _trim_history_to_budget(msgs, prompt_budget)
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)

    buf, held = "", ""
    stream    = None

    def _emit_not_last():
        nonlocal held
        seg = held.strip()
        if seg:
            yield (_strip_balanced_quotes(seg), False)
        held = ""

    try:
        stream = client.chat.completions.create(
            model=model_name,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
            frequency_penalty=0.6,   # discourage verbatim repetition / loops
            presence_penalty=0.3,    # nudge toward new topics across turns
            extra_body={"keep_alive": "30m"},  # keep model resident between turns
        )

        for ev in stream:
            if cancel_event is not None and cancel_event.is_set():
                try:
                    stream.close()
                except Exception:
                    pass
                return

            choice = (getattr(ev, "choices", None) or [None])[0]
            if not choice:
                continue
            delta = getattr(choice, "delta", None) or {}
            piece = getattr(delta, "content", None)
            if not piece:
                if getattr(choice, "finish_reason", None) in ("stop", "length", "content_filter"):
                    break
                continue

            buf      += piece
            start_idx = _split_on_sep(buf, SEP)
            if start_idx:
                segs = [s for s in (p.strip() for p in buf[:start_idx].split(SEP)) if s]
                if segs:
                    for _it in _emit_not_last():
                        yield _it
                    for s in segs[:-1]:
                        yield (_strip_balanced_quotes(s), False)
                    held = segs[-1] if segs else held
                buf = buf[start_idx:]

            if getattr(choice, "finish_reason", None) in ("stop", "length", "content_filter"):
                break

    except Exception:
        return
    finally:
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass
        stream = None

    if buf and not buf.endswith(SEP):
        buf += SEP
    if buf.strip():
        for _it in _emit_not_last():
            yield _it
        parts = [p.strip() for p in buf.split(SEP) if p.strip()]
        if parts:
            for p in parts[:-1]:
                yield (_strip_balanced_quotes(p), False)
            yield (_strip_balanced_quotes(parts[-1]), True)
            return

    last = held.strip()
    if last:
        yield (_strip_balanced_quotes(last), True)
        return

    yield ("", True)


# ─── Cancel / PreparedReply (identical to llm_module.py) ──────
def new_cancel_event():
    return threading.Event()

def cancel_stream(cancel_event: threading.Event) -> None:
    if cancel_event is not None:
        cancel_event.set()

class PreparedReply:
    """
    Runs llm_stream in a background thread and buffers results.
    Identical interface to llm_module.PreparedReply.
    """
    def __init__(self, history):
        self.cancel_event = new_cancel_event()
        self.q: Queue[Tuple[str, bool]] = Queue(maxsize=256)
        self._done = False
        self._t = threading.Thread(target=self._run, args=(history,), daemon=True)
        self._t.start()

    def _run(self, history):
        try:
            for chunk, is_last in llm_stream(history, cancel_event=self.cancel_event):
                self.q.put((chunk, is_last))
                if is_last:
                    break
        finally:
            self._done = True

    def is_ready(self) -> bool:
        return not self.q.empty()

    def get_chunk(self, timeout: float = 0.05) -> Optional[Tuple[str, bool]]:
        try:
            return self.q.get(timeout=timeout)
        except Empty:
            return None

    def close(self) -> None:
        try:
            self.cancel_event.set()
        except Exception:
            pass

def llm_prepare(history) -> PreparedReply:
    return PreparedReply(history)


def warmup() -> None:
    """Load the model into RAM before the interview starts so the first real
    turn does not pay the one-time cold-load (~tens of seconds on CPU).
    Also pins keep_alive so the model stays resident between turns."""
    try:
        client = OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)
        client.chat.completions.create(
            model=OLLAMA_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=1,
            extra_body={"keep_alive": "30m"},
        )
    except Exception:
        pass
