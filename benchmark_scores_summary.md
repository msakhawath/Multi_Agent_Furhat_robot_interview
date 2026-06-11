# SLM benchmark — scored summary (Data Science domain)

*Source: `benchmark_results/benchmark_all_20260601_092942.csv` (all six models, identical prompt/tasks/separator, CPU-only, ~2 GB free RAM). Coherence and instruction-following are 1–5 human ratings (suggested values — verify as the rater). Separator and latency are measured automatically. Warm latency excludes the cold-start (warm-up) row.*

## Aggregate (summed over 5 tasks)

| Rank | Model | Coherence /25 | Instruction /25 | Separator | One question | Avg words | Warm first-token | Warm total | Cold-start | Outcome |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | gemma3:4b | 24 | 24 | 5/5 | 5/5 | ~21 | ~5.3 s | ~13 s | ~151 s | Quality-optimal SLM |
| 2 | gemma3:1b | 23 | 22 | 3–4/5 | 5/5 | ~24 | ~2.8 s | ~6.6 s | ~55 s | **Deployed runtime** |
| 3 | llama3.2 | 23 | 22 | 5/5 | 5/5 | ~24 | ~3.8 s | ~11 s | ~92 s | Strong (prompt-sensitive) |
| 4 | phi4-mini | 18 | 22 | 4/5 | 5/5 | ~20 | ~3.5 s | ~10 s | ~109 s | Viable, colder tone |
| 5 | phi3:mini | 8 | 5 | n/a* | 0/5 | 17–187 | ~3.5 s | — | ~101 s | Failed — verbose, multi-question, hallucination |
| 6 | qwen3:4b | 5 | 5 | 0/5 | — | 0 | — | — | — | Failed — empty responses |

\* phi3:mini emits `|||` but spams several per reply with multiple questions, so its separator count is not meaningful.

## Per-task notes (the informative failures)

- **gemma3:4b** — clean on every formatting rule; only soft miss is the *feedback* task, where it asked another question instead of recognising the closing cue.
- **gemma3:1b** — matches 4b on one-question, length and warmth; its weakness is separator compliance (missed on *feedback* and *instruction_follow* this run; 4/5 in a repeat run). These are exactly the `MISSING_SEP` lapses the Safety/Policy agent repairs → RQ3 evidence.
- **llama3.2** — flipped from "failed" in Phase 1 to strong here; the earlier failure was prompt-dependent (hashtags, wrong separator), fixed by the explicit no-hashtags rule + `|||`.
- **phi4-mini** — follows rules but tone is cold/formal; *feedback* row used a partial separator `||` and a double `??`.
- **qwen3:4b** — empty output on all tasks (thinking-mode); unusable.
- **phi3:mini** — 17–187 words, 3–5 questions per reply, and hallucinated fabricated interview transcripts and an unrelated "Senior Software Engineer / Quantum Computing" task; unusable.

## How this maps to the thesis
- **RQ1**: gemma3:4b best satisfies the HRI criteria on the Data Science domain → confirmed.
- **Deployment / resource efficiency**: gemma3:1b gives ~76 % less memory (~1.2 GB vs ~5 GB) and ~2× faster warm responses, matching 4b on one-question/length/tone, at the cost of separator reliability — which the Safety agent recovers.
- **RQ3**: the 1b separator misses are precisely the failure mode the Safety/Policy agent is built to catch.

The fully scored per-response file is `benchmark_all_20260601_092942_scored.csv` (your suggested ratings filled into the empty columns; raw responses preserved).
