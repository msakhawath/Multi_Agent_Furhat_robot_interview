# 🤖 Furhat Robot Interview System

> **Master's Thesis** · Multimodal Conversational AI · Human-Robot Interaction · 2026

A **Furhat social robot** that conducts realistic, natural 10-minute job interviews for a *Junior Data Scientist* role — powered by a fully local AI pipeline (no GPU required).

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://your-app.streamlit.app)

---

## What it does

The robot listens to the candidate through a microphone, predicts *when* to speak using neural turn-taking models, generates a contextually appropriate response via a multi-agent LLM pipeline, and speaks back through the Furhat robot in real time.

**Key features:**
- **Natural turn-taking** — VAP + TurnGPT predict floor transfers without fixed silence timeouts
- **Barge-in support** — candidate can interrupt the robot mid-sentence
- **Multi-agent reasoning** — 5 LangGraph agents (Orchestrator, Interviewer, Prober, Feedback, Safety)
- **Resource-efficient** — CPU-only, ~1.2 GB RAM, runs on a standard laptop
- **Fully logged** — every turn's latency, interruption events, and content written to CSV

---

## System Architecture

```
User Speech
    │
    ▼
┌─────────────────────────────────────────────────────┐
│   ASR  (AssemblyAI streaming)                       │
└──────────────────┬──────────────────────────────────┘
                   │
       ┌───────────┴───────────┐
       ▼                       ▼
  VAP + TurnGPT           Orchestrator Agent
  (turn detection)             │
       │              ┌────────┼────────┐
       └──────────────► Interviewer  Prober  Feedback
                              └────────┼────────┘
                                       ▼
                              Safety/Policy Agent
                                       │
                                       ▼
                              TTS (OpenAI) + Furhat Robot
```

### Multi-Agent Pipeline (LangGraph)

| Agent | Role |
|---|---|
| **Orchestrator** | Routes each turn to the best specialist based on interview progress |
| **Interviewer** | Asks the next uncovered topic question |
| **Prober** | Follows up when the candidate gives a weak/short answer |
| **Feedback** | Briefly acknowledges the answer before moving on |
| **Safety/Policy** | Checks `\|\|\|` separator compliance and one-question rule; auto-corrects violations |

---

## Research Findings

### RQ1 — Which SLM best satisfies HRI criteria?

| Model | Coherence /25 | Instruction /25 | Separator /5 | 1st Token (s) | Status |
|---|---|---|---|---|---|
| gemma3:4b | 24 | 24 | 5/5 | ~5.3 s | Quality-optimal |
| **gemma3:1b** | 23 | 22 | 4/5 | **~2.8 s** | **Deployed ✓** |
| llama3.2 | 23 | 22 | 5/5 | ~3.8 s | Strong |
| phi4-mini | 18 | 22 | 4/5 | ~3.5 s | Viable |
| phi3:mini | 8 | 5 | — | ~3.5 s | Failed |
| qwen3:4b | 5 | 5 | 0/5 | — | Failed |

### RQ3 — How effective is the Safety/Policy layer?

The Safety agent detected and auto-corrected every `MISSING_SEP` formatting violation in real time, with zero false positives and no perceptible latency penalty.

---

## Interactive Demo

👉 **[Launch Streamlit App](https://your-app.streamlit.app)**
*(No robot hardware required — reads CSV research data only)*

---

## Running the Streamlit Showcase (no hardware needed)

```bash
pip install -r requirements_streamlit.txt
streamlit run streamlit_app.py
```

---

## Running the Full Robot System

> **Prerequisites:** Python 3.9+, Furhat robot (physical or SDK), Ollama, microphone.

### 1. Clone & install

```bash
git clone https://github.com/YOUR_USERNAME/furhat-robot-interview.git
cd furhat-robot-interview
pip install -r requirements.txt
```

### 2. Set up environment variables

```bash
cp .env.example .env
# Edit .env and add your AssemblyAI and OpenAI API keys
```

### 3. Clone external library dependencies

```bash
git clone https://github.com/ErikEkstedt/VoiceActivityProjection.git
git clone https://github.com/ErikEkstedt/TurnGPT.git
```

### 4. Download model weights

| File | Destination |
|---|---|
| `VAP_3mmz3t0u_50Hz_ad20s_134-epoch9-val_2.56.pt` | `VoiceActivityProjection/example/` |
| `vap.onnx` | `onnx/` |
| TurnGPT checkpoint | `Trained_TurnGPT/` |

### 5. Start Ollama

```bash
ollama pull gemma3:1b
ollama serve
```

### 6. Run

```bash
python multi_agent_main.py   # multi-agent version
python baseline_main.py      # baseline version
```

---

## Project Structure

```
furhat_robot_deploy/
├── streamlit_app.py          # Interactive research showcase
├── multi_agent_main.py       # Main controller — multi-agent version
├── baseline_main.py          # Main controller — baseline version
├── main.py                   # Original controller with full VAP/TurnGPT
├── config.py                 # Configuration (reads API keys from .env)
├── asr_module.py             # AssemblyAI streaming ASR
├── tts_module.py             # OpenAI TTS with streaming audio
├── llm_module_ollama.py      # Ollama LLM wrapper
├── furhat_module.py          # Furhat Remote API wrapper
├── vap_module.py             # Voice Activity Projection (PyTorch / ONNX)
├── turngpt_module.py         # TurnGPT turn-taking classifier
├── similarity.py             # Semantic similarity (all-MiniLM-L6-v2)
├── logger.py                 # CSV session logger
├── multi_agent/
│   ├── agents.py             # Five specialist agents
│   ├── graph.py              # LangGraph wiring
│   └── state.py              # Shared interview state
├── benchmark_results/        # SLM evaluation CSV files
├── logs/                     # Anonymised session logs (CSV)
├── benchmark_scores_summary.md
├── model_selection_justification.md
├── requirements.txt
├── requirements_streamlit.txt
└── .env.example
```

---

## Citation / Acknowledgements

- **VAP**: [ErikEkstedt/VoiceActivityProjection](https://github.com/ErikEkstedt/VoiceActivityProjection)
- **TurnGPT**: [ErikEkstedt/TurnGPT](https://github.com/ErikEkstedt/TurnGPT)
- **Furhat Remote API**: [furhat-io/python-sdk](https://github.com/furhat-io/python-sdk)
- **LangGraph**: [langchain-ai/langgraph](https://github.com/langchain-ai/langgraph)
