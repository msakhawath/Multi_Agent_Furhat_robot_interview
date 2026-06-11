# llm_module.py
"""
Lean LLM wrapper (OpenAI) — streaming chunks split by SEPARATOR
================================================================
- Uses config.gpt_system_prompt and config.SEPARATOR (trimmed to SEP).
- Streams assistant reply; splits on SEP; yields (chunk, is_last).
- Supports cancellation via threading.Event (for barge-in).
- Light history trimming against a prompt budget (rough token estimate).
"""

from __future__ import annotations
from typing import List, Dict, Tuple, Generator, Optional
import time, random, threading
from queue import Queue, Empty

from openai import OpenAI
from openai import APIConnectionError, APITimeoutError, RateLimitError, APIStatusError

import config
from config import gpt_system_prompt, SEPARATOR

# Robust delimiter (trim accidental spaces/newlines)
SEP = (SEPARATOR or "").strip()
if not SEP:
    # safe default if config forgot it
    SEP = " <|sep|> "

# ============================ TOKEN BUDGET HELPERS ============================

def _rough_token_count(text: str) -> int:
    """Very rough token estimate ≈ len/4; ensures >=1 for any non-empty string."""
    return max(1, len(text) // 4) if text else 0

def _estimate_tokens_in_messages(msgs: List[Dict[str, str]]) -> int:
    return sum(_rough_token_count(m.get("content", "")) for m in msgs)

def _trim_history_to_budget(messages: List[Dict[str, str]], max_total_tokens: int) -> List[Dict[str, str]]:
    """
    Keep system + recent turns so total ≲ budget.
    Returns a new list; does not mutate input.
    """
    if _estimate_tokens_in_messages(messages) <= max_total_tokens:
        return messages

    # Keep only the first system message (dedupe) + tail of non-system
    sys_msgs = [m for m in messages if m.get("role") == "system"]
    sys_msg = sys_msgs[0] if sys_msgs else None
    rest = [m for m in messages if m.get("role") != "system"]

    kept = ([sys_msg] if sys_msg else []) + rest[-40:]
    # If still over budget, drop from the older end of kept (after system)
    head = 1 if sys_msg else 0
    while len(kept) > head and _estimate_tokens_in_messages(kept) > max_total_tokens:
        kept.pop(head)  # remove the oldest non-system first
    return kept

# ============================== RETRY OPEN STREAM =============================

def _open_stream_with_retry(client: OpenAI, **kwargs):
    """
    Start streaming with light retry on transient errors (network, 429/5xx).
    Returns a streaming iterator compatible with: for chunk in stream
    """
    attempts = int(getattr(config, "OPENAI_MAX_RETRIES", 2))
    delay    = 0.35
    for i in range(attempts + 1):
        try:
            return client.chat.completions.create(stream=True, **kwargs)
        except (APIConnectionError, APITimeoutError, RateLimitError, APIStatusError):
            if i >= attempts:
                raise
            time.sleep(delay * random.uniform(0.8, 1.2))
            delay *= 2.0

# ================================= BUILD MSGS =================================

def build_messages(history: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """
    Compose OpenAI messages: single system prompt + history + SEP rule reminder.
    """
    msgs: List[Dict[str, str]] = []
    if gpt_system_prompt:
        msgs.append({"role": "system", "content": gpt_system_prompt})

    # accept already-sanitized history
    msgs.extend(history or [])

    # reinforce SEP rule (kept minimal)
    msgs.append({
        "role": "system",
        "content": f"Append the exact delimiter {SEP} after EVERY sentence or question. Keep replies concise (1–2 sentences).",
    })
    return msgs

# ================================ STREAMING API ===============================

def _strip_balanced_quotes(s: str) -> str:
    """Strip one pair of balanced quotes if present (", ', “”, ‘’)."""
    if not s:
        return s
    pairs = [('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")]
    for lq, rq in pairs:
        if s.startswith(lq) and s.endswith(rq) and len(s) >= 2:
            return s[1:-1].strip()
    return s

def _split_on_sep(buf: str, sep: str):
    """Return the index just after the last complete SEP in buf (integer)."""
    start = 0
    nsep = len(sep)
    while True:
        i = buf.find(sep, start)
        if i == -1:
            break
        start = i + nsep
    return start


def llm_stream(history: List[Dict[str, str]],
               cancel_event: Optional["threading.Event"] = None
               ) -> Generator[Tuple[str, bool], None, None]:
    """
    Stream the assistant reply and split it by SEP, yielding (chunk, is_last).
    - If cancel_event is set, closes stream and returns immediately.
    - Exactly one tuple will have is_last=True unless canceled early.
    """
    api_key = getattr(config, "OPENAI_API_KEY", "")
    if not api_key or not (api_key.startswith("sk-") or api_key.startswith("sk-proj-")):
        raise RuntimeError("Missing/invalid OPENAI_API_KEY in config.py")

    model_name  = getattr(config, "OPENAI_MODEL", "gpt-4o-mini")
    temperature = float(getattr(config, "OPENAI_TEMPERATURE", 0.7))
    top_p       = getattr(config, "OPENAI_TOP_P", None)
    max_tokens  = int(getattr(config, "OPENAI_MAX_TOKENS", 500))
    timeout_s   = float(getattr(config, "OPENAI_REQUEST_TIMEOUT", 30.0))
    max_retries = int(getattr(config, "OPENAI_MAX_RETRIES", 2))
    prompt_budget = int(getattr(config, "LLM_PROMPT_BUDGET_TOKENS", max(512, min(4096, max_tokens * 3))))

    msgs = build_messages(history or [])
    msgs = _trim_history_to_budget(msgs, prompt_budget)

    client = OpenAI(api_key=api_key, timeout=timeout_s, max_retries=max_retries)

    buf, held = "", ""
    stream = None

    def _emit_not_last():
        nonlocal held
        seg = held.strip()
        if seg:
            yield (_strip_balanced_quotes(seg), False)
        held = ""

    try:
        kwargs = dict(model=model_name, messages=msgs, temperature=temperature, max_tokens=max_tokens)
        if top_p is not None:
            try: kwargs["top_p"] = float(top_p)
            except Exception: pass

        stream = _open_stream_with_retry(client, **kwargs)

        for ev in stream:
            # Cancel?
            if cancel_event is not None and cancel_event.is_set():
                try: stream.close()
                except Exception: pass
                return

            # Parse delta content (skip tool/function deltas if any)
            choice = (getattr(ev, "choices", None) or [None])[0]
            if not choice:
                continue
            delta = getattr(choice, "delta", None) or {}
            piece = getattr(delta, "content", None)
            if not piece:
                # if tool_calls/role changes appear, ignore them
                if getattr(choice, "finish_reason", None) in ("stop", "length", "content_filter"):
                    break
                continue

            # Accumulate and split by SEP robustly
            buf += piece
            start_idx = _split_on_sep(buf, SEP)
            if start_idx:
                # segments up to last SEP already yielded above via held+emit
                segs = [s for s in (p.strip() for p in buf[:start_idx].split(SEP)) if s]
                if segs:
                    for _it in _emit_not_last():
                        yield _it
                    # keep only the last as held; push others as not-last
                    for s in segs[:-1]:
                        yield (_strip_balanced_quotes(s), False)
                    held = segs[-1] if segs else held
                buf = buf[start_idx:]

            # termination signal
            if getattr(choice, "finish_reason", None) in ("stop", "length", "content_filter"):
                break

    except Exception:
        # End cleanly on any error (no dummy text)
        return
    finally:
        try:
            if stream is not None:
                stream.close()
        except Exception:
            pass
        stream = None

    # Finalize: ensure buffer is flushed like model had ended with SEP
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

    yield ("", True)  # defensive empty last

# === Controller-facing helpers (prepare/cancel) ===

def new_cancel_event():
    return threading.Event()

def cancel_stream(cancel_event: "threading.Event") -> None:
    if cancel_event is not None:
        cancel_event.set()

class PreparedReply:
    """
    Lightweight prepared-reply buffer for the controller.
    - Spawns a background thread that runs llm_stream and buffers (chunk, is_last).
    - .is_ready() becomes True as soon as the first chunk is available.
    - .get_chunk(timeout) pops the next chunk; returns None if not ready.
    - .close() cancels the underlying stream (useful on barge-in).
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
