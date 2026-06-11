# =============================================================
# multi_agent/agents.py  —  The Five Specialist Agents
# =============================================================
# Each agent is a Python function that:
#   1. Reads the shared state (the notepad)
#   2. Calls the runtime model (gemma3:1b) via Ollama with a FOCUSED prompt
#   3. Writes the response back into the state
#
# Agent pipeline per turn:
#   Orchestrator → Interviewer | Prober | Feedback → Safety/Policy
#
# This is the key difference from the baseline:
#   BASELINE:    one giant prompt handles everything
#   MULTI-AGENT: each agent has a short, focused prompt
#                → faster, more reliable, easier to debug
# =============================================================

from openai import OpenAI
from multi_agent.state import InterviewState, INTERVIEW_TOPICS

# ── Ollama client ────────────────────────────────────────────
# Ollama runs locally on your computer and exposes an API
# that looks identical to OpenAI's API. So we use the OpenAI
# library but point it at localhost instead of the cloud.
_client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
)

MODEL = "gemma3:1b"     # 1B variant — fits in ~1.2GB RAM for local deployment
                        # gemma3:4b was validated in benchmarking as the optimal
                        # quality model; 1B is used here for hardware feasibility
SEP   = "|||"           # sentence separator (same as benchmark)


import logging as _logging
_llm_log = _logging.getLogger("llm_call")

def _trim_history(history: list, max_turns: int = 6) -> list:
    """
    Keep only the last 6 messages (3 exchanges).
    Prevents prompt from growing every turn — that was causing
    latency to increase from 13s → 38s → 79s progressively.
    """
    return history[-max_turns:] if len(history) > max_turns else history


def _call_llm(system_prompt: str, user_message: str, max_tokens: int = 80) -> str:
    """
    A simple helper that calls the configured MODEL (gemma3:1b) and returns the full response.
    Every agent uses this — they just pass different prompts.
    """
    try:
        resp = _client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message},
            ],
            temperature=0.5,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        # Log the REAL error so you can debug it
        _llm_log.error(f"LLM call failed → model={MODEL} error={type(e).__name__}: {e}")
        return f"Could you elaborate on that? {SEP}"


# =============================================================
# AGENT 1: Orchestrator
# =============================================================
# The manager. It reads the conversation and decides:
#   → Is the answer good enough? → move to next topic (Interviewer)
#   → Is the answer too vague?   → probe deeper (Prober)
#   → Are all topics done?        → close the interview (Feedback)
#
# IMPORTANT: The Orchestrator does NOT generate any speech.
# It only makes a routing DECISION. The actual words come
# from one of the three specialist agents below.
# =============================================================

# Phrases that signal the user wants to end the interview
_EXIT_PHRASES = [
    # Time / availability
    "not interested", "have to go", "i need to go", "i must go",
    "don't have time", "no time", "not now", "maybe later",
    "i have to leave", "i'm leaving", "don't have any time",
    "don't have time to contact", "no time to contact",
    # Stopping the interview
    "finish the interview", "end the interview", "stop the interview",
    "close this interview", "close the interview", "let's close",
    "finish it", "please finish", "end it", "stop it",
    "wrap up", "wrap it up", "conclude", "let's conclude",
    # Polite refusals
    "can we finish", "can i finish", "want to stop", "need to stop",
    "no thank you", "no thanks", "don't want to", "i'm done",
    "that's all", "goodbye", "bye", "not going to answer",
    "i don't want to continue", "i cannot continue",
    "not going to continue", "i want to leave",
]

def _wants_to_exit(msg: str) -> bool:
    """Returns True if the user is signalling they want to end the interview."""
    return any(phrase in msg for phrase in _EXIT_PHRASES)


def orchestrator_agent(state: InterviewState) -> InterviewState:
    """
    Routes to the correct agent using fast rules — NO LLM call.
    This keeps latency low by removing one LLM call per turn.
    """
    last_msg      = (state.get("last_user_message") or "").lower().strip()
    topics_done   = state.get("topics_covered", [])
    phase         = state.get("interview_phase", "opening")
    probed        = state.get("probed_current_topic", False)
    current_topic = state.get("current_topic", "")

    # Rule 0: EXIT INTENT — user wants to stop → close immediately
    # Must be checked BEFORE anything else so the robot never
    # ignores a user who says "I have to go" or "no thank you".
    if phase != "opening" and _wants_to_exit(last_msg):
        return {**state, "next_agent": "feedback", "interview_phase": "closing"}

    # Rule 1: Opening phase → always start with Interviewer
    if phase == "opening":
        return {**state, "next_agent": "interviewer", "interview_phase": "main"}

    # Rule 2: All topics covered → close the interview
    remaining = [t for t in INTERVIEW_TOPICS if t not in topics_done]
    if not remaining:
        return {**state, "next_agent": "feedback", "interview_phase": "closing"}

    # Rule 3: Probe if answer seems weak (pure rules, no LLM needed)
    word_count   = len(last_msg.split())
    vague_phrases = [
        "i don't know", "not sure", "not really", "i think", "i guess",
        "no experience", "not familiar", "never done", "maybe", "not much",
    ]
    is_too_short = word_count < 8
    is_vague     = any(p in last_msg for p in vague_phrases)

    if (is_too_short or is_vague) and not probed:
        return {**state, "next_agent": "prober"}

    # Rule 4: Answer is good enough → move to next topic
    new_covered = topics_done + (
        [current_topic] if current_topic and current_topic not in topics_done else []
    )
    # Recompute remaining AFTER adding the current topic. Otherwise the
    # just-finished topic is still first in `remaining`, so next_topic would
    # equal current_topic and the Interviewer would ask the same topic twice.
    next_remaining = [t for t in INTERVIEW_TOPICS if t not in new_covered]
    if not next_remaining:
        # That was the last topic → close the interview.
        return {
            **state,
            "next_agent":      "feedback",
            "interview_phase": "closing",
            "topics_covered":  new_covered,
        }
    return {
        **state,
        "next_agent":           "interviewer",
        "current_topic":        next_remaining[0],
        "topics_covered":       new_covered,
        "probed_current_topic": False,
    }


# =============================================================
# AGENT 2: Interviewer
# =============================================================
# Asks ONE focused question about the current topic.
# Its prompt is SHORT — just "ask a question about X".
# This is much faster and more reliable than asking one giant
# LLM to handle the whole interview.
# =============================================================

def interviewer_agent(state: InterviewState) -> InterviewState:
    """
    Asks one interview question about the current topic.
    Writes the question into state["response"].
    """
    topic   = state.get("current_topic", "your experience")
    history = _trim_history(state.get("history", []))

    # Build a short conversation summary so the agent
    # doesn't repeat a question that was already asked.
    recent = ""
    if history:
        recent = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in history)

    INTERVIEWER_PROMPT = f"""You are a warm, professional job interviewer at DataTech Berlin.
You are interviewing for a Junior Data Scientist role.

Your task: Ask EXACTLY ONE question about the topic: "{topic}"

Rules:
- ONE question only. Never two.
- Under 30 words total.
- Start with ONE filler word only — choose just one of: Great! / Interesting! / Thanks for sharing! Do NOT list multiple fillers.
- End each sentence with {SEP}
- Do NOT use quotation marks or pipe characters in your response.
- Do NOT repeat questions already asked.

Recent conversation:
{recent if recent else "(start of interview)"}"""

    question = _call_llm(INTERVIEWER_PROMPT, f"Ask about: {topic}")
    return {**state, "response": question}


# =============================================================
# AGENT 3: Prober
# =============================================================
# The Orchestrator sends the conversation here when the
# candidate gives a vague or too-short answer.
# The Prober uses the STAR method (Situation, Task, Action,
# Result) to dig deeper before moving to the next topic.
# =============================================================

def prober_agent(state: InterviewState) -> InterviewState:
    """
    Asks a STAR-method follow-up question about the last answer.
    Writes the follow-up into state["response"].
    Sets probed_current_topic = True so we don't probe twice.
    """
    last_msg = state.get("last_user_message", "")
    topic    = state.get("current_topic", "your experience")

    PROBER_PROMPT = f"""You are a job interviewer. The candidate gave a vague answer about "{topic}".
Ask ONE follow-up question using STAR method (Situation, Task, Action, Result).

Strict rules:
- Exactly ONE sentence. No second sentence. No commentary like "let's dig deeper".
- Under 25 words.
- End with {SEP}
- No quotation marks, no pipe characters."""

    follow_up = _call_llm(PROBER_PROMPT, f"Candidate said: {last_msg}")
    return {**state, "response": follow_up, "probed_current_topic": True}


# =============================================================
# AGENT 4: Feedback
# =============================================================
# Called when all topics are done. Gives the candidate a brief,
# professional closing statement. Does NOT reveal a decision.
# =============================================================

def feedback_agent(state: InterviewState) -> InterviewState:
    """
    Gives a professional closing statement to end the interview.
    """
    topics_done = state.get("topics_covered", [])

    FEEDBACK_PROMPT = f"""You are closing a job interview. Speak directly to the candidate.
Say ONLY the closing words — do NOT say "here is a closing statement" or any meta-commentary.

Say something like: Thank you so much for your time today. We will review your responses and be in touch shortly.

Rules:
- Speak directly. No preamble. No meta-text.
- Under 30 words.
- Do NOT reveal a hiring decision.
- End each sentence with {SEP}
- No quotation marks."""

    closing = _call_llm(FEEDBACK_PROMPT, "Say the closing words now.", max_tokens=80)
    return {**state, "response": closing}


# =============================================================
# AGENT 5: Safety / Policy Controller
# =============================================================
# This agent sits AFTER every specialist agent and BEFORE
# the robot speaks. It is the last checkpoint — a quality gate.
#
# It checks three things automatically (no LLM needed):
#   Rule 1 — Multiple questions?  → keep only the first one
#   Rule 2 — Response too long?   → trim to first sentence
#   Rule 3 — Missing separator?   → add it so TTS splits correctly
#
# Then it calls gemma3:4b for one smart check:
#   Rule 4 — Off-topic or harmful? → replace with a safe fallback
#
# CRITICAL FOR YOUR THESIS:
#   Every violation is logged in state["safety_log"].
#   This gives you real data to answer RQ3 (failure modes).
#   In your user study you will see WHICH rules fired and HOW OFTEN.
# =============================================================

# Allowed interview topics — anything wildly outside these is off-topic
_ALLOWED_TOPICS = [
    # Data Science domain keywords
    "data", "machine learning", "python", "model", "algorithm", "neural",
    "deep learning", "sql", "database", "visualization", "pandas", "numpy",
    "sklearn", "tensorflow", "pytorch", "statistics", "regression", "classification",
    "clustering", "feature", "preprocessing", "cleaning", "pipeline", "accuracy",
    "precision", "recall", "f1", "overfitting", "underfitting", "training",
    "dataset", "analysis", "insight", "pattern", "prediction", "jupyter",
    "notebook", "github", "api", "cloud", "spark", "hadoop", "tableau", "power bi",
    # General interview keywords
    "experience", "education", "skill", "work", "team", "communication",
    "problem", "goal", "career", "interview", "company", "datatech", "berlin",
    "challenge", "situation", "result", "action", "project", "background",
    # Conversational keywords
    "tell me", "describe", "explain", "example", "time", "elaborate",
    "feedback", "ready", "begin", "thank", "check", "running", "properly",
    "working", "test", "understand", "hear", "listen", "okay", "fine",
    "yes", "no", "maybe", "sure", "great", "interesting", "thanks", "sorry",
]


def _count_questions(text: str) -> int:
    """Count how many question marks appear in the text."""
    return text.count("?")


def _first_sentence_only(text: str) -> str:
    """
    Extract only the first complete sentence from the response.
    Used when the response has multiple questions.
    A sentence ends at the separator ||| or at a question mark.
    """
    # Try splitting on separator first
    if SEP in text:
        parts = [p.strip() for p in text.split(SEP) if p.strip()]
        if parts:
            # Return first non-empty part + separator
            return parts[0] + f" {SEP}"
    # Fallback: split at first question mark
    if "?" in text:
        idx = text.index("?")
        return text[:idx + 1].strip() + f" {SEP}"
    return text


def _is_off_topic(response: str, last_user_msg: str) -> bool:
    """
    Fast rule-based off-topic check (no LLM call needed).
    Returns True if the response looks completely unrelated
    to a professional job interview context.
    """
    combined = (response + " " + last_user_msg).lower()
    # If any allowed keyword appears, it is probably on-topic
    for keyword in _ALLOWED_TOPICS:
        if keyword in combined:
            return False
    # If none of the allowed keywords appear, flag as off-topic
    return True


def safety_agent(state: InterviewState) -> InterviewState:
    """
    Quality gate: checks and corrects the response before speaking.
    Logs every violation for RQ3 analysis.

    Violations caught:
        MULTI_QUESTION  — response had more than one question mark
        TOO_LONG        — response exceeded 60 words
        MISSING_SEP     — separator ||| was absent
        OFF_TOPIC       — response seems unrelated to the interview
    """
    import re as _re
    raw          = state.get("response", "").strip()
    # Strip quotes immediately — the model often wraps responses in "..."
    # which causes MISSING_SEP false positives and leaks into speech.
    response     = _re.sub(r'^["“‘]+|["”’]+$', '', raw).strip()
    response     = response.replace('"', '').replace('“', '').replace('”', '')
    # Normalise partial / over-long pipe runs (|| or |||| → |||) BEFORE the
    # MISSING_SEP check, so a model that emitted "||" instead of "|||" is not
    # falsely flagged and then doubled into "||? |||".
    response     = _re.sub(r'\|{2,}', SEP, response)

    last_user    = state.get("last_user_message", "")
    agent_ran    = state.get("next_agent", "unknown")
    safety_log   = list(state.get("safety_log", []))   # running log across turns
    violations   = []   # violations found THIS turn

    original_response = response

    # ── Rule 1: Multiple questions → keep only the first ────────
    if _count_questions(response) > 1:
        violations.append("MULTI_QUESTION")
        response = _first_sentence_only(response)

    # ── Rule 2: Too long → trim to first sentence ────────────────
    word_count = len(response.split())
    if word_count > 60:
        violations.append("TOO_LONG")
        response = _first_sentence_only(response)

    # ── Rule 3: Missing separator → add it ──────────────────────
    # Only append the separator. Never inject a "?" — doing so turned
    # statements (e.g. the Feedback closing) into questions.
    if SEP not in response:
        violations.append("MISSING_SEP")
        response = response.rstrip() + f" {SEP}"

    # ── Rule 4: Off-topic check (LLM call for borderline cases) ─
    # Only call the LLM if the fast rule-based check flags it,
    # to avoid adding latency to every turn.
    if _is_off_topic(response, last_user):
        SAFETY_PROMPT = """You are a safety checker for a job interview robot.
Read the robot's response and answer with one word only:
- "safe"   → the response is appropriate for a professional job interview
- "unsafe" → the response is off-topic, harmful, or completely unrelated

Be lenient — only flag genuinely inappropriate content."""

        verdict = _call_llm(
            SAFETY_PROMPT,
            f"Robot response: {response}",
            max_tokens=5,
        ).strip().lower()

        if "unsafe" in verdict:
            violations.append("OFF_TOPIC")
            # Replace with a neutral safe fallback
            response = f"Could you tell me more about your professional background? {SEP}"

    # ── Log this turn's violations ───────────────────────────────
    if violations:
        import logging
        log = logging.getLogger("safety_agent")
        log.warning(
            f"[SAFETY] Agent={agent_ran} | Violations={violations} | "
            f"Original='{original_response[:80]}' | Fixed='{response[:80]}'"
        )
        safety_log.append({
            "agent":     agent_ran,
            "topic":     state.get("current_topic", ""),
            "violations": violations,
            "original":  original_response,
            "fixed":     response,
        })
    else:
        # No violations — still log a clean pass for your thesis data
        safety_log.append({
            "agent":      agent_ran,
            "topic":      state.get("current_topic", ""),
            "violations": [],
            "original":   response,
            "fixed":      response,
        })

    return {**state, "response": response, "safety_log": safety_log}
