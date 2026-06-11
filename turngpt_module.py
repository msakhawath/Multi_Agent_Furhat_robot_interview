# turngpt_module.py
"""
TurnGPT scorer module (robust load + shaping + strict partial caps)

Public API
----------
- warm_up_turngpt() -> bool
- turngpt_cache_clear() -> None
- get_turngpt_score(
      history: List[Dict[str, str]],
      partial: Optional[str] = None,
      for_prepare: bool = False
  ) -> float

Overview
--------
This module provides a lightweight "turn-taking" scorer based on a fine-tuned GPT-2
checkpoint (TurnGPT). It estimates the probability that a dedicated turn-shift token
(TS) would appear *next* given a dialogue context. The higher the probability, the
more likely it is that the user has completed their turn and the system may yield
or respond.

Key features
------------
1) Safe fallback:
   - If model/tokenizer fail to load, no exceptions are raised to callers;
     the scorer returns a small floor value (0.05) so the pipeline continues.

2) Config-driven:
   - Reads the following symbols from an optional `config.py`:
       TURNGPT_DIR
       TURNGPT_MAX_CTX_TOKENS
       TURNGPT_DEBUG
       TURNGPT_PARTIAL_CAP_YIELD
       TURNGPT_PARTIAL_CAP_PREPARE
   - If missing, sane defaults are used.

3) Shaping (ported + tuned from a prior version):
   - Heuristics add variance and structure to raw probabilities:
     short-utterance penalties, weak/strong punctuation effects, dangling-token
     penalties, and a gentle "squash" to avoid extremes sticking at 0/1.

4) Strict partial caps:
   - For in-progress speech (`partial`), the score is hard-clamped by caps.
     The cap used depends on `for_prepare` (prepare vs yield).

5) LRU caching:
   - The final step that computes P(TS next | prompt) is cached by prompt string.

Return value
------------
A float in [0, 1] with shaping applied (and partial caps if applicable).
No rounding is performed.

Special tokens
--------------
- TS token: "<ts>" (the turn-shift marker to score)
- Speaker markers: "<s1>" for user, "<s2>" for assistant (used to build prompt)

Typical usage
-------------
- Call `warm_up_turngpt()` once at startup to load/warm model.
- During runtime:
    - For partial ASR hypothesis: `get_turngpt_score(history, partial=..., for_prepare=...)`
    - For committed user turn:    `get_turngpt_score(history)` (no `partial`)

Notes
-----
- The prompt builder uses the last assistant message (if present), the TS token,
  and the current/last user text to mimic the TurnGPT pre-training format.
- For *final* (committed) user text without strong punctuation, a "." is appended
  to the prompt only (virtual end punctuation), which often makes scores more
  stable without altering user-visible content.
"""

from __future__ import annotations

# ---------- Standard library imports ----------
from typing import List, Dict, Optional
import os
import re
import threading
from functools import lru_cache

# ---------- Third-party imports ----------
import torch
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

# ---------- Optional configuration ----------
try:
    # If present, this module can override defaults (paths, caps, debug, etc.)
    import config  # type: ignore
except Exception:
    config = None  # If missing or broken, we fall back to built-ins.


# ============================== Runtime configuration ==============================

# Select device: prefer CUDA if available, otherwise CPU.
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"

# Use float16 on CUDA (faster, smaller); otherwise float32.
DTYPE: torch.dtype = torch.float16 if DEVICE == "cuda" else torch.float32

# Resolve model directory:
# - default to "<repo>/Trained_TurnGPT"
# - allow override via config.TURNGPT_DIR
HERE = os.path.abspath(os.path.dirname(__file__))
DEFAULT_MODEL_DIR = os.path.join(HERE, "Trained_TurnGPT")
MODEL_DIR: str = str(getattr(config, "TURNGPT_DIR", DEFAULT_MODEL_DIR))

# Context length (left-truncation side); also debug flag
MAX_CTX_TOKENS: int = int(getattr(config, "TURNGPT_MAX_CTX_TOKENS", 256))
DEBUG: bool = bool(getattr(config, "TURNGPT_DEBUG", False))

# Special tokens used by the TurnGPT formatting
TS_TOKEN = "<ts>"   # Turn-shift token to score
S1 = "<s1>"         # User side marker
S2 = "<s2>"         # Assistant side marker

# Partial caps: stabilize in-progress scoring for prepare vs yield paths.
# - Yield cap: lower → more conservative "user finished" detection from partials.
# - Prepare cap: higher → allow early prefetch without over-committing.
_PARTIAL_CAP_YIELD: float = float(getattr(config, "TURNGPT_PARTIAL_CAP_YIELD", 0.45))
_PARTIAL_CAP_PREP: float = float(getattr(config, "TURNGPT_PARTIAL_CAP_PREPARE", 0.58))

# ============================== Singletons / internals ==============================

# A lock to protect one-time model/tokenizer load in multi-threaded contexts.
_load_lock = threading.Lock()

# Tokenizer/model singletons, filled by `_ensure_loaded()`.
_tok: Optional[GPT2TokenizerFast] = None
_model: Optional[GPT2LMHeadModel] = None

# Cached numeric id for the TS token, set after loading.
_ts_id: Optional[int] = None

# Pre-compiled whitespace regex for fast normalization.
_ws_re = re.compile(r"\s+")


# ============================== Helpers ==============================

def _norm(text: str) -> str:
    """
    Normalize whitespace to single spaces and trim ends.

    Parameters
    ----------
    text : str
        Any input string (possibly None upstream; we guard with `or ""`).

    Returns
    -------
    str
        Normalized and stripped text.
    """
    # Replace runs of whitespace with a single space; then strip.
    return _ws_re.sub(" ", (text or "")).strip()


def _ensure_loaded() -> bool:
    """
    Lazily load the tokenizer and model (thread-safe).
    - Safe: never raises to callers; prints error and returns False on failure.
    - Ensures pad/eos tokens exist; adds custom special tokens if missing and
      resizes embeddings accordingly.
    - Performs a tiny forward pass (warm-up).
    - Commits the singletons only after a successful load+warm.

    Returns
    -------
    bool
        True if model/tokenizer are loaded and ready; False otherwise.
    """
    global _tok, _model, _ts_id

    # Fast path: already loaded.
    if _tok is not None and _model is not None:
        return True

    # Protect against races on first load.
    with _load_lock:
        # Double-checked locking.
        if _tok is not None and _model is not None:
            return True
        try:
            # Verify directory exists; otherwise bail out safely.
            if not os.path.isdir(MODEL_DIR):
                print(f"[TurnGPT] Model dir not found: {MODEL_DIR}")
                return False

            # Load tokenizer; set left truncation (we keep the most recent context).
            tok = GPT2TokenizerFast.from_pretrained(MODEL_DIR)
            tok.truncation_side = "left"

            # Load model weights/config from the same directory.
            model = GPT2LMHeadModel.from_pretrained(MODEL_DIR)

            # Ensure EOS/PAD are defined; add EOS if missing and resize embeddings.
            if tok.eos_token is None:
                tok.add_special_tokens({"eos_token": "</s>"})
                model.resize_token_embeddings(len(tok))
            tok.pad_token = tok.eos_token
            model.config.pad_token_id = tok.pad_token_id

            # Ensure our three custom special tokens exist; add and resize if needed.
            specials_to_add = []
            for t in (TS_TOKEN, S1, S2):
                tid = tok.convert_tokens_to_ids(t)
                # Some tokenizers return `None` for unknown; some return the unk id.
                if tid is None or tid == tok.unk_token_id or tid < 0:
                    specials_to_add.append(t)
            if specials_to_add:
                tok.add_special_tokens({"additional_special_tokens": specials_to_add})
                model.resize_token_embeddings(len(tok))

            # Resolve the numeric id of the TS token now; bail if still missing.
            ts_id = tok.convert_tokens_to_ids(TS_TOKEN)
            if ts_id is None or ts_id < 0:
                print(f"[TurnGPT] Missing special token {TS_TOKEN}")
                return False

            # Move model to device/dtype and set eval/no-grad.
            model.to(DEVICE, dtype=DTYPE).eval()
            torch.set_grad_enabled(False)

            # Do a tiny warm-up pass to initialize caches/K/V and JIT paths.
            with torch.inference_mode():
                dummy = tok(
                    "warm up " + TS_TOKEN,
                    return_tensors="pt",
                    add_special_tokens=False,
                    truncation=True,
                    max_length=MAX_CTX_TOKENS,
                )
                _ = model(input_ids=dummy["input_ids"].to(DEVICE))

            # Commit loaded artifacts only after successful warm-up.
            _tok, _model, _ts_id = tok, model, ts_id
            return True

        except Exception as e:
            # Never raise to caller; log and return a safe False.
            print("[TurnGPT] load failed:", e)
            return False


@lru_cache(maxsize=8192)
def _p_ts_next(prompt: str) -> float:
    """
    Compute P(next token is TS_TOKEN | `prompt`) with a single forward step.
    The result is cached by `prompt` string (LRU).

    Parameters
    ----------
    prompt : str
        Fully formed TurnGPT prompt (speaker markers + text + spaces).

    Returns
    -------
    float
        Probability in [0, 1]; if model isn't ready, returns 0.05 as a safe floor.
    """
    # If load fails, return a small floor so upstream logic stays alive.
    if not _ensure_loaded():
        return 0.05

    # Tokenize the full prompt; do not add model BOS/EOS; left-truncate to context.
    enc = _tok(  # type: ignore
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_CTX_TOKENS,
    )
    # Move to the selected device.
    ids = enc["input_ids"].to(DEVICE)  # type: ignore

    # One forward pass; we only need the last step's logits.
    with torch.inference_mode():
        logits = _model(input_ids=ids).logits[0, -1]  # type: ignore
        ts_logit = logits[_ts_id]                     # type: ignore

        # Softmax only for the last position using log-sum-exp for numerical stability.
        prob = torch.exp(ts_logit - torch.logsumexp(logits, dim=-1)).item()

        # Clamp to [0, 1] just in case of any edge numeric noise.
        return float(max(0.0, min(1.0, prob)))


def _build_prompt(history: List[Dict[str, str]], latest_user: str) -> str:
    """
    Build the TurnGPT prompt from dialogue history and the latest user text.

    Format
    ------
    If a last assistant message exists:
        "<s2> {last_bot} <ts> <s1> {latest_user} "
    Otherwise:
        "<s1> {latest_user} "

    Notes
    -----
    - The trailing space is intentional; GPT-2 tokenization often benefits from
      a space before the next token.
    - We normalize whitespace for both retrieved texts.

    Parameters
    ----------
    history : List[Dict[str, str]]
        A dialogue list of {"role": "assistant"|"user", "content": "..."}.
    latest_user : str
        The user string to place at the end of the prompt.

    Returns
    -------
    str
        A prompt string tailored for TurnGPT scoring.
    """
    # Find the most recent assistant message (if any).
    last_bot = ""
    for msg in reversed(history):
        if (msg.get("role") or "").lower() == "assistant":
            last_bot = _norm(msg.get("content", ""))
            break

    # Compose the prompt depending on whether we found a last assistant turn.
    if last_bot:
        return f"{S2} {last_bot} {TS_TOKEN} {S1} {latest_user} "
    return f"{S1} {latest_user} "


# ============================== Shaping heuristics ==============================

# Words that, if they end an utterance, suggest it's incomplete (mild penalty).
_CONJ = {"and", "but", "so", "or", "because", "that", "which"}

# Punctuation categories:
_END_PUNCT = (".", "!", "?")      # Strong enders → small boost.
_WEAK_PUNCT = (",", ":", ";", "…")  # Weak enders → mild penalty.

# Heuristic scalars:
_SHORT_LEN_CUTOFF = 3     # If fewer than this many words → scale down.
_SHORT_LEN_SCALE = 0.25   # Scale factor for very short utterances.
_CONJ_END_SCALE = 0.35    # Scale factor if last token is a conjunction.
_WEAK_PUNCT_SCALE = 0.50  # Scale factor for weak punctuation ending.
STRONG_BOOST_KEEP = 0.65  # Keep fraction of (1 - p) on strong enders: p = 1 - (1-p)*keep.
DANGLING_SCALE = 0.50     # Penalty when string seems to end mid-token/character.
SQUASH_POWER = 0.25       # Gentle squash to avoid extreme saturation at 0/1.


def _shape(raw_p: float, text: str, is_partial: bool = False) -> float:
    """
    Apply heuristic shaping to a raw probability.

    Effects
    -------
    - Penalize very short sequences and conjunction-final endings.
    - Penalize weak punctuation endings; softly boost strong punctuation endings.
    - Penalize "dangling" ends (unfinished tokens, only for partials).
    - Apply a gentle squash nonlinearity to add curvature (less stickiness at 0/1).

    Parameters
    ----------
    raw_p : float
        Raw probability in [0, 1].
    text : str
        The surface text (partial or final) to analyze for heuristics.
    is_partial : bool, default=False
        If True, apply dangling penalty (useful for in-progress speech).

    Returns
    -------
    float
        Shaped probability in [0, 1].
    """
    s = _norm(text)
    words = s.split()
    n = len(words)
    last = words[-1].lower() if n else ""

    p = max(0.0, min(1.0, float(raw_p)))

    if n < _SHORT_LEN_CUTOFF:
        p *= _SHORT_LEN_SCALE
    if last in _CONJ:
        p *= _CONJ_END_SCALE

    if s.endswith(_WEAK_PUNCT):
        p *= _WEAK_PUNCT_SCALE

    if s.endswith(_END_PUNCT):
        p = 1 - (1 - p) * STRONG_BOOST_KEEP

    # Apply dangling penalty only for partials
    if is_partial:
        if re.search(r"[A-Za-z]\-$", s) or re.search(r"\b\w$", s):
            p *= DANGLING_SCALE

    shaped = float(1.0 / (1.0 + ((1.0 - p) / max(1e-6, p)) ** SQUASH_POWER))
    return max(0.0, min(1.0, shaped))



# ============================== Public API ==============================

def warm_up_turngpt() -> bool:
    """
    Ensure the model/tokenizer are loaded and perform a tiny warm-up.

    Returns
    -------
    bool
        True if warm-up succeeded; False otherwise.
    """
    ok = _ensure_loaded()
    if not ok:
        return False

    # Touch the cached scorer once to populate LRU path and JIT branches.
    _ = _p_ts_next(f"{S1} warmup ")
    return True


def turngpt_cache_clear() -> None:
    """
    Clear the LRU cache for `_p_ts_next`. Useful for debugging/tuning.
    """
    _p_ts_next.cache_clear()  # type: ignore


def get_turngpt_score(
    history: List[Dict[str, str]],
    partial: Optional[str] = None,
    for_prepare: bool = False,
) -> float:
    """
    Compute a (shaped) probability that the turn should yield, given dialogue context.

    Parameters
    ----------
    history : List[Dict[str, str]]
        A list of messages, each item a dict with keys "role" and "content".
        Roles should be "assistant" or "user".
    partial : Optional[str], default=None
        If provided, treated as an *in-progress* (non-final) user hypothesis.
        Partial scores are **strictly capped** (different caps for prepare vs yield).
    for_prepare : bool, default=False
        If True, uses the "prepare" cap for partials; otherwise uses the "yield" cap.

    Returns
    -------
    float
        A probability in [0, 1] with shaping applied (and caps for partials).
        If the model is not available, returns a small floor (0.05).
    """
    # If we cannot load, return a safe floor without raising.
    if not _ensure_loaded():
        return 0.05

    # Determine whether this is partial or final scoring and obtain text.
    is_partial = bool(partial)
    if is_partial:
        # Use the partial hypothesis as-is (normalized).
        latest = _norm(partial or "")
    else:
        # For final scoring, take the most recent committed user message.
        latest = ""
        for msg in reversed(history):
            if (msg.get("role") or "").lower() == "user":
                latest = _norm(msg.get("content", ""))
                break
        # If nothing to score (e.g., empty history), return floor.
        if not latest:
            return 0.05

    # For finals: if no strong punctuation, append '.' **in the prompt only**.
    if (not is_partial) and not latest.endswith(_END_PUNCT):
        latest_for_prompt = latest + "."
    else:
        latest_for_prompt = latest

    # Build the prompt and query the model (cached).
    prompt = _build_prompt(history, latest_for_prompt)
    raw_p = _p_ts_next(prompt)

    # Choose cap for partials; no cap for finals.
    cap = _PARTIAL_CAP_PREP if for_prepare else _PARTIAL_CAP_YIELD

    # --- Strict cap for partials *before* shaping ---
    if is_partial:
        # Ensure `raw_p` is a valid probability first, then clamp to cap.
        raw_p = min(max(0.0, raw_p), cap)

    # Apply shaping heuristics on the original surface text (without the virtual '.').
    shaped = _shape(raw_p, latest, is_partial=is_partial)

    # --- Strict cap for partials *after* shaping ---
    if is_partial:
        shaped = min(shaped, cap)

    # Final clamp and debug print (if enabled).
    score = float(max(0.0, min(1.0, shaped)))

    if DEBUG:
        print(
            f"[TurnGPT] prepare={for_prepare} partial={is_partial} "
            f"raw={raw_p:.4f} shaped={score:.4f} text='{latest[:80]}'"
        )

    return score
