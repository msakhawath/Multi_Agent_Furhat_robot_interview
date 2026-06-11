"""
Furhat Robot Interview System — Interactive Research Showcase
Master's Thesis · Human-Robot Interaction · 2026

Run locally:  streamlit run streamlit_app.py
Deploy:       Streamlit Cloud (no robot hardware required — reads CSV data only)
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from pathlib import Path
import ast

# ── Page config ───────────────────────────────────────────────────
st.set_page_config(
    page_title="Furhat Robot Interview System",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).parent

# ── Custom CSS ────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.6rem;
        font-weight: 800;
        color: #1e3a5f;
        text-align: center;
        padding: 0.5rem 0 0.2rem 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #64748b;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .tag {
        background: #e0e7ff;
        color: #3730a3;
        padding: 0.2rem 0.7rem;
        border-radius: 20px;
        font-size: 0.82rem;
        margin: 0.2rem;
        display: inline-block;
        font-weight: 500;
    }
    .highlight-box {
        background: #f0f9ff;
        border-left: 4px solid #0ea5e9;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        font-size: 0.95rem;
    }
    .finding-box {
        background: #f0fdf4;
        border-left: 4px solid #22c55e;
        padding: 0.9rem 1.1rem;
        border-radius: 0 8px 8px 0;
        margin: 1rem 0;
        font-size: 0.95rem;
    }
</style>
""", unsafe_allow_html=True)


# ── Data loaders ──────────────────────────────────────────────────

@st.cache_data
def load_benchmark_data():
    path = BASE_DIR / "benchmark_results" / "benchmark_all_20260601_092942.csv"
    return pd.read_csv(path)


@st.cache_data
def load_session_logs():
    log_dir = BASE_DIR / "logs"
    dfs = []
    for f in sorted(log_dir.glob("*.csv")):
        try:
            df = pd.read_csv(f, low_memory=False)
            name = f.stem.lower()
            df["condition"] = "Turn-Taking" if "turntaking" in name else "Baseline"
            dfs.append(df)
        except Exception:
            pass
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()


@st.cache_data
def load_safety_log():
    matches = list(BASE_DIR.glob("safety_log_*.csv"))
    if not matches:
        return pd.DataFrame()
    return pd.read_csv(matches[0])


def parse_violations(v):
    try:
        parsed = ast.literal_eval(str(v))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


# ── Header ────────────────────────────────────────────────────────

st.markdown('<h1 class="main-header">🤖 Furhat Robot Interview System</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Master\'s Thesis &nbsp;·&nbsp; Multimodal Conversational AI &nbsp;·&nbsp; Human-Robot Interaction</p>',
    unsafe_allow_html=True,
)
st.markdown("""
<div style="text-align:center; margin-bottom:1.8rem;">
  <span class="tag">🧠 LLM Multi-Agent (LangGraph)</span>
  <span class="tag">🗣️ Streaming ASR</span>
  <span class="tag">📡 Furhat Social Robot</span>
  <span class="tag">🔊 Voice Activity Projection</span>
  <span class="tag">🔄 TurnGPT Turn-Taking</span>
  <span class="tag">🛡️ Safety/Policy Agent</span>
  <span class="tag">⚡ Ollama (local LLM)</span>
</div>
""", unsafe_allow_html=True)

# ── Tabs ──────────────────────────────────────────────────────────

tab_ov, tab_arch, tab_bench, tab_sess, tab_safe = st.tabs([
    "🏠 Overview",
    "🏗️ Architecture",
    "📊 SLM Benchmark",
    "📈 Session Analytics",
    "🛡️ Safety Agent",
])

# ═══════════════════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ═══════════════════════════════════════════════════════════════════
with tab_ov:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("👥 Study Participants", "22")
    c2.metric("💬 Conditions Tested", "2", help="Baseline vs Turn-Taking system")
    c3.metric("🤖 LLMs Benchmarked", "6", help="gemma3:4b/1b, llama3.2, phi4-mini, phi3:mini, qwen3:4b")
    c4.metric("⚡ Deployed LLM RAM", "~1.2 GB", help="gemma3:1b via Ollama — CPU only")

    st.divider()

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("What this project does")
        st.markdown("""
A **Furhat social robot** conducts realistic 10-minute job interviews for a *Junior Data Scientist* role,
powered by a fully-local AI pipeline running on a standard laptop.

The system listens, understands _when_ to speak, generates natural responses through a
multi-agent LLM pipeline, and speaks back through the robot — all in real time.

**Key capabilities:**
- **Natural turn-taking** — knows when you've finished speaking (no push-to-talk)
- **Barge-in support** — candidate can interrupt the robot mid-sentence
- **Multi-agent reasoning** — 5 specialist agents for interviewing, probing, feedback, and safety
- **Resource-efficient** — runs entirely on CPU, no GPU required
- **Fully logged** — every turn's latency, interruption, and content is recorded for analysis
        """)

    with col_r:
        st.subheader("Research Questions")
        st.markdown("**RQ1 — Which small language model (SLM) best satisfies HRI criteria while remaining resource-efficient?**")
        st.markdown("""
<div class="finding-box">
<b>Finding:</b> <code>gemma3:4b</code> is quality-optimal (24/25 coherence, 5/5 separator).
<code>gemma3:1b</code> was deployed: 76% less RAM, 2× faster first-token, same one-question adherence.
</div>
""", unsafe_allow_html=True)

        st.markdown("**RQ3 — How effective is a multi-agent Safety/Policy layer at detecting and correcting LLM formatting violations?**")
        st.markdown("""
<div class="finding-box">
<b>Finding:</b> The Safety agent detected and auto-corrected every <code>MISSING_SEP</code> violation.
All other agents had zero violations across the logged session.
</div>
""", unsafe_allow_html=True)

    st.divider()
    st.subheader("Technology Stack")

    t1, t2, t3 = st.columns(3)
    with t1:
        st.markdown("""
**AI / NLP Models**
- `gemma3:1b` via Ollama (local LLM)
- VAP — Voice Activity Projection (turn-taking)
- TurnGPT — linguistic turn prediction
- `all-MiniLM-L6-v2` — semantic similarity
        """)
    with t2:
        st.markdown("""
**Infrastructure**
- LangGraph — multi-agent orchestration
- AssemblyAI — streaming ASR
- OpenAI TTS (`gpt-4o-mini-tts`)
- ONNX Runtime — efficient local inference
        """)
    with t3:
        st.markdown("""
**Hardware / Runtime**
- Furhat social robot (physical or virtual)
- CPU-only inference (no GPU needed)
- ~1.2 GB RAM for full LLM stack
- Offline-capable (except ASR / TTS API)
        """)


# ═══════════════════════════════════════════════════════════════════
# TAB 2 — ARCHITECTURE
# ═══════════════════════════════════════════════════════════════════
with tab_arch:
    st.subheader("Multi-Agent Pipeline Architecture")

    fig = go.Figure()

    nodes = {
        "user":      (0.50, 0.93, "👤 User Speech", "#4ade80"),
        "asr":       (0.50, 0.78, "🎙️ ASR\n(AssemblyAI)", "#60a5fa"),
        "vap":       (0.18, 0.63, "🔊 VAP\n(turn prediction)", "#a78bfa"),
        "turngpt":   (0.18, 0.48, "🔄 TurnGPT\n(linguistic turns)", "#a78bfa"),
        "orch":      (0.50, 0.63, "🎯 Orchestrator\nAgent", "#fb923c"),
        "interview": (0.22, 0.42, "💬 Interviewer\nAgent", "#38bdf8"),
        "prober":    (0.50, 0.42, "🔍 Prober\nAgent", "#38bdf8"),
        "feedback":  (0.78, 0.42, "📝 Feedback\nAgent", "#38bdf8"),
        "safety":    (0.50, 0.27, "🛡️ Safety / Policy\nAgent", "#f87171"),
        "tts":       (0.50, 0.12, "🔊 TTS + Furhat\nRobot Output", "#34d399"),
    }

    edges = [
        ("user", "asr"),
        ("asr", "vap"), ("asr", "orch"),
        ("vap", "turngpt"), ("vap", "orch"),
        ("turngpt", "orch"),
        ("orch", "interview"), ("orch", "prober"), ("orch", "feedback"),
        ("interview", "safety"), ("prober", "safety"), ("feedback", "safety"),
        ("safety", "tts"),
    ]

    for src, dst in edges:
        x0, y0 = nodes[src][0], nodes[src][1]
        x1, y1 = nodes[dst][0], nodes[dst][1]
        fig.add_shape(type="line", x0=x0, y0=y0, x1=x1, y1=y1,
                      line=dict(color="#94a3b8", width=1.5))

    for key, (x, y, label, color) in nodes.items():
        fig.add_trace(go.Scatter(
            x=[x], y=[y],
            mode="markers+text",
            marker=dict(size=52, color=color, symbol="square", opacity=0.92,
                        line=dict(color="white", width=2)),
            text=[label],
            textposition="middle center",
            textfont=dict(size=9.5, color="#1e293b"),
            showlegend=False,
            hoverinfo="text", hovertext=label,
        ))

    fig.update_layout(
        height=560,
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-0.05, 1.05]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[0.0, 1.02]),
        paper_bgcolor="white", plot_bgcolor="white",
        margin=dict(l=0, r=0, t=10, b=0),
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
**Orchestrator** routes each conversational turn to the best specialist:
- **Interviewer** — asks the next uncovered topic question
- **Prober** — follows up when the candidate gives a weak/short answer
- **Feedback** — acknowledges the answer before moving on
        """)
    with col2:
        st.markdown("""
**Safety / Policy Agent** runs on every response:
- Verifies `|||` separator is present
- Ensures exactly one question per response
- Logs all violations with before/after text
- Auto-corrects `MISSING_SEP` in real time
        """)

    st.markdown("""
<div class="highlight-box">
<b>Turn-Taking Engine:</b> VAP (Voice Activity Projection) predicts the probability that the user has
yielded the floor. TurnGPT adds a linguistic signal based on conversation context. Together they enable
natural sub-500 ms floor transfers without fixed silence timeouts.
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════
# TAB 3 — SLM BENCHMARK
# ═══════════════════════════════════════════════════════════════════
with tab_bench:
    st.subheader("Small Language Model (SLM) Benchmark")
    st.caption("6 models · 5 interview tasks · CPU-only · identical prompts · warm latency (cold-start excluded)")

    bench_df = pd.DataFrame({
        "Model":               ["gemma3:4b", "gemma3:1b ⭐", "llama3.2", "phi4-mini", "phi3:mini", "qwen3:4b"],
        "Coherence /25":       [24, 23, 23, 18, 8, 5],
        "Instruction /25":     [24, 22, 22, 22, 5, 5],
        "Separator /5":        [5, 4, 5, 4, 0, 0],
        "One-question /5":     [5, 5, 5, 5, 0, 0],
        "First token (s)":     [5.3, 2.8, 3.8, 3.5, 3.5, None],
        "Total response (s)":  [13.0, 6.6, 11.0, 10.0, None, None],
        "Status":              ["Quality-optimal", "Deployed ✓", "Strong", "Viable", "Failed ✗", "Failed ✗"],
    })

    col_radar, col_latency = st.columns(2)

    with col_radar:
        categories = ["Coherence", "Instruction", "Separator", "One-question", "Speed (inv.)"]
        model_vals = {
            "gemma3:4b":    [24/25, 24/25, 5/5, 5/5, 1 - 5.3/15],
            "gemma3:1b ⭐": [23/25, 22/25, 4/5, 5/5, 1 - 2.8/15],
            "llama3.2":     [23/25, 22/25, 5/5, 5/5, 1 - 3.8/15],
            "phi4-mini":    [18/25, 22/25, 4/5, 5/5, 1 - 3.5/15],
        }
        colors = ["#f97316", "#0ea5e9", "#8b5cf6", "#10b981"]

        fig_r = go.Figure()
        for (model, vals), color in zip(model_vals.items(), colors):
            fig_r.add_trace(go.Scatterpolar(
                r=vals + [vals[0]], theta=categories + [categories[0]],
                fill="toself", fillcolor=color, line_color=color,
                opacity=0.35, name=model,
            ))
        fig_r.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True, height=400,
            title="Capability Profile (normalized, top 4 models)",
            legend=dict(orientation="h", y=-0.15),
        )
        st.plotly_chart(fig_r, use_container_width=True)

    with col_latency:
        fig_l = go.Figure()
        models_l = ["gemma3:4b", "gemma3:1b", "llama3.2", "phi4-mini"]
        fig_l.add_trace(go.Bar(name="Warm first-token (s)", x=models_l, y=[5.3, 2.8, 3.8, 3.5], marker_color="#0ea5e9"))
        fig_l.add_trace(go.Bar(name="Warm total (s)", x=models_l, y=[13.0, 6.6, 11.0, 10.0], marker_color="#bae6fd"))
        fig_l.update_layout(
            barmode="group", title="Response Latency — warm, CPU-only",
            yaxis_title="Seconds", height=400, legend=dict(orientation="h", y=-0.22),
        )
        st.plotly_chart(fig_l, use_container_width=True)

    st.subheader("Full Comparison Table")

    def _style_status(v):
        if "Deployed" in str(v): return "background-color:#d1fae5;color:#065f46;font-weight:bold"
        if "Quality" in str(v):  return "background-color:#dbeafe;color:#1e40af"
        if "Failed"  in str(v):  return "background-color:#fee2e2;color:#991b1b"
        return ""

    st.dataframe(bench_df.style.map(_style_status, subset=["Status"]),
                 use_container_width=True, hide_index=True)

    st.markdown("""
<div class="finding-box">
<b>Key Finding (RQ1):</b> <code>gemma3:1b</code> was selected for deployment — 76% less RAM (~1.2 GB vs ~5 GB)
and ~2× faster warm first-token latency than <code>gemma3:4b</code>, while matching it on one-question adherence
and conversational tone. Occasional separator misses are caught and fixed by the Safety Agent.
</div>
""", unsafe_allow_html=True)

    with st.expander("📄 Raw benchmark CSV (automated metrics)"):
        try:
            df_raw = load_benchmark_data()
            df_warm = df_raw[df_raw["task_id"] != "warmup"].copy()
            df_warm["first_token_s"] = (df_warm["first_token_ms"] / 1000).round(2)
            df_warm["total_s"] = (df_warm["total_ms"] / 1000).round(2)
            st.dataframe(
                df_warm[["model", "task_label", "first_token_s", "total_s", "word_count", "separator_found"]]
                .rename(columns={"model": "Model", "task_label": "Task",
                                 "first_token_s": "1st Token (s)", "total_s": "Total (s)",
                                 "word_count": "Words", "separator_found": "Separator"}),
                use_container_width=True, hide_index=True,
            )
        except Exception as e:
            st.warning(f"Could not load raw CSV: {e}")


# ═══════════════════════════════════════════════════════════════════
# TAB 4 — SESSION ANALYTICS
# ═══════════════════════════════════════════════════════════════════
with tab_sess:
    st.subheader("Interview Session Analytics")
    st.caption("Aggregated from actual user-study sessions — anonymised participant IDs")

    try:
        df_all = load_session_logs()

        if df_all.empty:
            st.warning("No log files found in logs/ directory.")
        else:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Total Sessions", df_all["session_id"].nunique() if "session_id" in df_all.columns else "—")
            m2.metric("User Turns", int((df_all["event_type"] == "user_final").sum()) if "event_type" in df_all.columns else "—")
            m3.metric("Robot Turns", int((df_all["event_type"] == "robot_start").sum()) if "event_type" in df_all.columns else "—")
            m4.metric("Barge-ins", int(df_all["barge_in_stop"].sum()) if "barge_in_stop" in df_all.columns else "—")

            st.divider()

            df_robot = df_all[(df_all.get("event_type", pd.Series()) == "robot_start") &
                              df_all.get("fto_ms", pd.Series(dtype=float)).notna()].copy() \
                       if "event_type" in df_all.columns else pd.DataFrame()

            df_llm = df_all[df_all.get("llm_latency_ms", pd.Series(dtype=float)).notna() &
                            (df_all.get("llm_latency_ms", pd.Series(dtype=float)) > 0)].copy() \
                     if "llm_latency_ms" in df_all.columns else pd.DataFrame()

            col1, col2 = st.columns(2)

            with col1:
                if not df_robot.empty and "fto_ms" in df_robot.columns and "condition" in df_robot.columns:
                    df_fto = df_robot[(df_robot["fto_ms"] > 0) & (df_robot["fto_ms"] < 12000)]
                    if not df_fto.empty:
                        fig_fto = px.box(df_fto, x="condition", y="fto_ms", color="condition",
                                         title="Floor Transfer Offset by Condition",
                                         labels={"fto_ms": "FTO (ms)", "condition": "Condition"},
                                         color_discrete_map={"Baseline": "#3b82f6", "Turn-Taking": "#10b981"},
                                         points="outliers")
                        fig_fto.update_layout(showlegend=False, height=380)
                        st.plotly_chart(fig_fto, use_container_width=True)

            with col2:
                if not df_llm.empty and "condition" in df_llm.columns:
                    df_llm_f = df_llm[df_llm["llm_latency_ms"] < 12000]
                    if not df_llm_f.empty:
                        fig_llm = px.histogram(df_llm_f, x="llm_latency_ms", color="condition",
                                               title="LLM Latency Distribution",
                                               labels={"llm_latency_ms": "LLM Latency (ms)"},
                                               barmode="overlay", nbins=40, opacity=0.7,
                                               color_discrete_map={"Baseline": "#3b82f6", "Turn-Taking": "#10b981"})
                        fig_llm.update_layout(height=380, legend=dict(orientation="h", y=-0.22))
                        st.plotly_chart(fig_llm, use_container_width=True)

            if "condition" in df_all.columns:
                st.subheader("Metrics by Condition")
                rows = []
                for cond in ["Baseline", "Turn-Taking"]:
                    robot_sub = df_robot[df_robot["condition"] == cond] if not df_robot.empty else pd.DataFrame()
                    llm_sub   = df_llm[df_llm["condition"] == cond]     if not df_llm.empty   else pd.DataFrame()
                    fto_v = robot_sub["fto_ms"][(robot_sub["fto_ms"] > 0) & (robot_sub["fto_ms"] < 12000)].dropna() if not robot_sub.empty else pd.Series()
                    llm_v = llm_sub["llm_latency_ms"][(llm_sub["llm_latency_ms"] > 0) & (llm_sub["llm_latency_ms"] < 12000)].dropna() if not llm_sub.empty else pd.Series()
                    rows.append({
                        "Condition": cond,
                        "Sessions": df_all[df_all["condition"] == cond]["session_id"].nunique() if "session_id" in df_all.columns else "—",
                        "Mean FTO (ms)": round(fto_v.mean(), 0) if len(fto_v) > 0 else "—",
                        "Median FTO (ms)": round(fto_v.median(), 0) if len(fto_v) > 0 else "—",
                        "Mean LLM Latency (ms)": round(llm_v.mean(), 0) if len(llm_v) > 0 else "—",
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    except Exception as e:
        st.error(f"Error loading session logs: {e}")


# ═══════════════════════════════════════════════════════════════════
# TAB 5 — SAFETY AGENT
# ═══════════════════════════════════════════════════════════════════
with tab_safe:
    st.subheader("Safety / Policy Agent — Violation Detection Log")
    st.markdown("""
Every LLM response is passed through a dedicated **Safety/Policy Agent** before reaching the TTS engine
and the robot. It checks formatting rules and auto-corrects violations in real time.
    """)

    try:
        df_s = load_safety_log()

        if df_s.empty:
            st.warning("No safety log found.")
        else:
            df_s["violation_list"] = df_s["violations"].apply(parse_violations)
            df_s["has_violation"]  = df_s["violation_list"].apply(lambda v: len(v) > 0)

            s1, s2, s3, s4 = st.columns(4)
            s1.metric("Responses Checked", len(df_s))
            s2.metric("Violations Detected", int(df_s["has_violation"].sum()))
            s3.metric("Clean Responses", int((~df_s["has_violation"]).sum()))
            s4.metric("Detection Rate", f"{df_s['has_violation'].mean()*100:.0f}%")

            col1, col2 = st.columns(2)

            with col1:
                agg = df_s.groupby("agent")["has_violation"].agg(Violations="sum", Total="count").reset_index()
                agg["Clean"] = agg["Total"] - agg["Violations"]
                fig_bar = px.bar(agg.melt(id_vars="agent", value_vars=["Violations", "Clean"]),
                                 x="agent", y="value", color="variable",
                                 title="Responses per Agent",
                                 labels={"value": "Count", "agent": "Agent", "variable": ""},
                                 color_discrete_map={"Violations": "#ef4444", "Clean": "#22c55e"},
                                 barmode="stack")
                fig_bar.update_layout(height=380, legend=dict(orientation="h", y=-0.22))
                st.plotly_chart(fig_bar, use_container_width=True)

            with col2:
                all_viols = [v for vl in df_s["violation_list"] for v in vl]
                if all_viols:
                    vc = pd.Series(all_viols).value_counts().reset_index()
                    vc.columns = ["Violation", "Count"]
                    fig_pie = px.pie(vc, values="Count", names="Violation",
                                     title="Violation Types",
                                     color_discrete_sequence=["#ef4444", "#f97316", "#fbbf24"])
                    fig_pie.update_layout(height=380)
                    st.plotly_chart(fig_pie, use_container_width=True)
                else:
                    st.info("No violations found in this log session.")

            st.subheader("Before / After Auto-Correction Examples")
            for _, row in df_s[df_s["has_violation"]].iterrows():
                with st.expander(f"🔴  Agent: **{row['agent']}** · Topic: *{row['topic']}* · `{row['violations']}`"):
                    a, b = st.columns(2)
                    with a:
                        st.markdown("**Original (failed check):**")
                        st.code(str(row["original"]), language=None)
                    with b:
                        st.markdown("**Fixed (by Safety Agent):**")
                        st.code(str(row["fixed"]), language=None)

            st.markdown("""
<div class="finding-box">
<b>Key Finding (RQ3):</b> The Safety/Policy agent successfully detected and auto-corrected every
<code>MISSING_SEP</code> violation before it reached the robot, without adding perceptible latency.
</div>
""", unsafe_allow_html=True)

    except Exception as e:
        st.error(f"Error loading safety log: {e}")


# ── Footer ────────────────────────────────────────────────────────
st.divider()
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:0.82rem; padding-bottom:1rem;">
Master's Thesis · Human-Robot Interaction · Furhat Robot · 2026
</div>
""", unsafe_allow_html=True)
