# Model selection — justification (Chapter 5/6)

*Numbers below are from the Data Science benchmark run `benchmark_results/benchmark_all_20260601_092942.csv` (all six models, identical prompt/tasks/separator), plus the single-model run `benchmark_gemma3-1b_local_20260601_085728.csv`. Latencies are CPU-only on the deployment laptop (~2 GB free RAM). "Warm" latency excludes the one-time cold-start model load.*

---

## Option A — concise version (single paragraph)

Model selection was guided by the human–robot interaction (HRI) criteria defined in Chapter 3 rather than by raw generation quality alone, since the system is intended to run on commodity hardware as part of an embodied, real-time interview agent. Six small language models were benchmarked on five standardised Data Science interview tasks under an identical prompt and separator. gemma3:4b was the strongest candidate, achieving full separator compliance (5/5), exactly one question per turn (5/5), appropriate length (~21 words on average) and a consistently warm interviewer tone. However, on the target machine gemma3:4b required ~5 GB of RAM, producing a ~151 s cold-start load (heavy swapping with only ~2 GB free) and ~13 s warm response times. The 1-billion-parameter variant, gemma3:1b, was therefore selected as the runtime model: it matched gemma3:4b on single-question compliance (5/5), length and tone, and roughly halved warm response latency (~2.8 s to first token, ~6.6 s total) while using ~1.2 GB of RAM — a ~76 % memory reduction — and remaining fully local with no server dependency during interviews. Its one weakness was separator compliance, which varied between 3/5 and 4/5 across runs; notably, these are precisely the `MISSING_SEP` lapses that the Safety/Policy agent detects and repairs at runtime. The deployment choice is thus a resource-efficiency finding: gemma3:4b is the quality-optimal small model, and gemma3:1b is the feasibility-optimal runtime model on the target platform.

---

## Option B — fuller version (with the RQ1 table and scope argument)

Consistent with the thesis focus on *small* language models and on-device feasibility, candidate models were evaluated against the HRI criteria established in Chapter 3 — instruction following, output formatting (separator compliance), response length, latency, and conversational tone — rather than against generic generation benchmarks. Six SLMs were tested on five standardised Data Science interview tasks (warm-up, STAR-style probing, weak-answer handling, closing feedback, and explicit instruction following) under one identical configuration.

The results (Table X) cleanly separate the models. gemma3:4b satisfied every formatting criterion (separator 5/5, one question per turn 5/5, ~21 words on average) with the warmest tone, and llama3.2 performed comparably (5/5, 5/5) with a natural tone — a notable change from Phase 1, where llama3.2 failed; that earlier failure was prompt-dependent (hashtags, wrong separator) and disappeared once the prompt explicitly forbade hashtags and used the simpler `|||` separator. phi4-mini followed all formatting rules in 4/5 tasks but with a colder, more formal register. The two clear failures were qwen3:4b, which returned empty responses on all five tasks (its internal "thinking" mode produced no usable output), and phi3:mini, which violated both the length and one-question rules on every task (17–187 words, three to five questions each) and repeatedly hallucinated meta-content such as fabricated interview transcripts and unrelated task instructions. These results answer RQ1: among the evaluated SLMs, gemma3:4b best satisfies the HRI criteria for Furhat interview tasks.

Deployment introduced a hardware constraint not captured by quality alone. On the target machine (CPU-only, ~2 GB free RAM), gemma3:4b required ~5 GB of memory, producing a ~151 s cold-start model load and ~13 s warm response times — impractical for fluid turn-taking. The runtime model was therefore set to gemma3:1b, the smallest member of the same family, preserving the gemma instruction-tuning lineage and tone. In the benchmark gemma3:1b matched gemma3:4b on single-question compliance (5/5), length (~24 words) and warmth, while reducing memory use to ~1.2 GB (~76 % less), roughly halving warm latency (~2.8 s to first token, ~6.6 s total) and cutting the cold-start to ~55 s. Crucially, that cold-start load is triggered by the startup health-check (`_check_ollama` issues a warm-up call before the interview begins), so the candidate never waits for model loading during the session. gemma3:1b's only consistent weakness was separator compliance (3/5–4/5 across runs); because these `MISSING_SEP` lapses are detected and repaired by the Safety/Policy agent, they do not propagate to the spoken output — an example of the multi-agent architecture compensating for a small-model limitation (RQ3). Larger general-purpose models (e.g. 7B–12B+ variants on the university GPU server) were treated as out of scope as a deployment target: they fall outside the SLM definition central to this work, and hosting them would reintroduce the server dependency and network latency that an on-device design seeks to avoid. The final configuration — gemma3:1b as the feasibility-optimal runtime model, with gemma3:4b documented as the quality-optimal small model — directly supports the resource-efficiency dimension of RQ1.

---

## Measured figures (for Table X / quick reference)

| Model | Separator | One question | Avg words | Warm first-token | Warm total | Cold-start | Verdict |
|---|---|---|---|---|---|---|---|
| gemma3:4b | 5/5 | 5/5 | ~21 | ~5.3 s | ~13 s | ~151 s | Quality-optimal |
| llama3.2 | 5/5 | 5/5 | ~24 | ~3.8 s | ~11 s | ~92 s | Strong (prompt-sensitive) |
| gemma3:1b | 3–4/5 | 5/5 | ~24 | ~2.8 s | ~6.6 s | ~55 s | **Deployed runtime** |
| phi4-mini | 4/5 | 5/5 | ~20 | ~3.5 s | ~10 s | ~109 s | Viable, colder tone |
| qwen3:4b | 0/5 | — | 0 | — | — | — | Failed (empty output) |
| phi3:mini | 5/5* | 0/5 | 17–187 | ~3.5 s | — | ~101 s | Failed (verbose, multi-question, hallucination) |

\* phi3:mini emits the separator but spams several per reply with multiple questions, so high separator count is not meaningful. Warm latencies exclude the cold-start row (warm-up task); they are averaged over the remaining four tasks. RAM: gemma3:4b ≈ 5 GB, gemma3:1b ≈ 1.2 GB.
