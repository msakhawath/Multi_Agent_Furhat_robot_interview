"""
ASR Module (Partial + Final) — revised
- Uses config for SAMPLE_RATE / ASR_BLOCKSIZE / ASR_DEVICE_INDEX
- Keeps VAP fed while robot speaks (ring buffer continues)
- Mutes AssemblyAI uplink + suppresses partial/final emissions when paused
- Single, correct reset() that drains the result queue
"""

import time
import threading
from collections import deque
from queue import Queue, Empty
from typing import Optional, Tuple

import numpy as np
import sounddevice as sd
from assemblyai.streaming.v3 import (
    StreamingClient, StreamingClientOptions,
    StreamingEvents, TurnEvent, StreamingError,
    StreamingParameters, SpeechModel
)

import config  # expects: ASSEMBLYAI_API_KEY, SAMPLE_RATE, ASR_BLOCKSIZE, ASR_DEVICE_INDEX, ASR_PARTIAL_DEBOUNCE_MS

# =============================================================================
# Module state
# =============================================================================

# Runtime flags
_running: bool = False
_ASR_PAUSED: bool = False  # False = normal (emit + upload), True = mute uplink & suppress emits

# AssemblyAI client / thread
_client: Optional[StreamingClient] = None
_stream_thread: Optional[threading.Thread] = None

# Microphone stream
_sd_stream: Optional[sd.InputStream] = None

# Queues
_audio_q: Queue[Optional[bytes]] = Queue(maxsize=64)   # mic → ASR bytes (muted when paused)
_result_q: Queue[Tuple[str, str]] = Queue(maxsize=64)  # ("partial"/"final", text)

# Ring buffer (for VAP): always filled, even when paused
_RING_SR = int(getattr(config, "SAMPLE_RATE", 16000))
_RING_MAX_SEC = 8.0
_RING_MAX_SAMPLES = int(_RING_SR * _RING_MAX_SEC) if (_RING_SR := int(getattr(config, "SAMPLE_RATE", 16000))) else 128000  # safety
_ring: deque[np.ndarray] = deque()
_ring_len_samples: int = 0
_ring_lock = threading.Lock()

# Partial debounce (optional)
_PARTIAL_DEBOUNCE_MS = int(getattr(config, "ASR_PARTIAL_DEBOUNCE_MS", 100))
_last_partial_text: str = ""
_last_partial_emit_ms: int = 0

# =============================================================================
# Helpers
# =============================================================================

def _now_ms() -> int:
    return int(time.time() * 1000)

# =============================================================================
# Microphone callback (real-time)
# =============================================================================
def _sd_callback(indata, frames, time_info, status) -> None:
    """
    - Captures mic audio (int16 mono @ SAMPLE_RATE).
    - Feeds ring buffer (for VAP) ALWAYS.
    - Sends audio bytes to ASR uplink ONLY when not paused.
    """
    global _ring_len_samples
    blk = np.asarray(indata.reshape(-1), dtype=np.int16, order="C").copy()

    # Ring buffer for VAP
    with _ring_lock:
        _ring.append(blk)
        _ring_len_samples += blk.size
        while _ring_len_samples > _RING_MAX_SAMPLES and _ring:
            oldest = _ring.popleft()
            _ring_len_samples -= int(oldest.size)

    # Uplink (token-saving): mute while paused
    if _running and (not _ASR_PAUSED):
        try:
            _audio_q.put_nowait(blk.tobytes())
        except Exception:
            pass

# =============================================================================
# ASR event handlers
# =============================================================================
def _on_turn(self: StreamingClient, event: TurnEvent) -> None:
    # make them global before any reference/assignment in this function
    global _last_partial_text, _last_partial_emit_ms

    if _ASR_PAUSED:
        return

    txt = (event.transcript or "").strip()
    if not txt:
        return

    if not getattr(event, "end_of_turn", False):
        # Partial with debounce
        now = _now_ms()
        if txt == _last_partial_text and (now - _last_partial_emit_ms) < _PARTIAL_DEBOUNCE_MS:
            return
        _last_partial_text = txt
        _last_partial_emit_ms = now
        try:
            _result_q.put_nowait(("partial", txt))
        except Exception:
            pass
        return

    # Final
    try:
        _result_q.put_nowait(("final", txt))
    except Exception:
        pass
    _last_partial_text = ""
    _last_partial_emit_ms = 0


def _on_error(self: StreamingClient, error: StreamingError) -> None:
    import sys
    print(f"[ASR ERROR] {error}", file=sys.stderr)

# =============================================================================
# Streaming worker
# =============================================================================
def _audio_generator():
    while _running:
        try:
            item = _audio_q.get(timeout=0.03)
        except Empty:
            continue
        if item is None:
            break
        yield item

def _run_stream() -> None:
    try:
        _client.stream(_audio_generator())
    except Exception:
        pass
    finally:
        try:
            _client.disconnect(terminate=True)
        except Exception:
            pass

# =============================================================================
# Public API
# =============================================================================
def start_asr_stream(device: Optional[int] = None) -> None:
    """
    Start microphone + AssemblyAI streaming.
    - Enforces mono, SAMPLE_RATE, int16.
    - Spawns background streaming thread.
    """
    global _client, _stream_thread, _sd_stream, _running

    if _running:
        return

    # Flush queues
    try:
        while True: _ = _audio_q.get_nowait()
    except Empty:
        pass
    try:
        while True: _ = _result_q.get_nowait()
    except Empty:
        pass

    _running = True

    # Mic stream
    dev = device if device is not None else getattr(config, "ASR_DEVICE_INDEX", None)
    blocksize = int(getattr(config, "ASR_BLOCKSIZE", int(_RING_SR * 0.05)))
    _sd_stream = sd.InputStream(
        samplerate=_RING_SR,
        channels=1,
        dtype="int16",
        blocksize=blocksize,
        callback=_sd_callback,
        device=dev
    )
    _sd_stream.start()

    # AssemblyAI client
    _client = StreamingClient(
        StreamingClientOptions(
            api_key=config.ASSEMBLYAI_API_KEY,
            api_host="streaming.assemblyai.com"
        )
    )
    _client.on(StreamingEvents.Turn, _on_turn)
    _client.on(StreamingEvents.Error, _on_error)

    # Connect
    _client.connect(StreamingParameters(sample_rate=_RING_SR, speech_model=SpeechModel.universal_streaming_english))

    # Stream thread
    _stream_thread = threading.Thread(target=_run_stream, name="ASRStream", daemon=True)
    _stream_thread.start()

def stop_asr_stream() -> None:
    global _running, _stream_thread, _sd_stream, _client
    _running = False
    try:
        _audio_q.put_nowait(None)
    except Exception:
        pass
    try:
        if _sd_stream is not None:
            _sd_stream.stop()
            _sd_stream.close()
    except Exception:
        pass
    _sd_stream = None
    try:
        if _client is not None:
            _client.disconnect(terminate=True)
    except Exception:
        pass
    if _stream_thread is not None and _stream_thread.is_alive():
        _stream_thread.join(timeout=1.0)
    _stream_thread = None
    _client = None

def has_new_result() -> bool:
    return not _result_q.empty()

def get_result() -> Optional[Tuple[str, str]]:
    try:
        return _result_q.get_nowait()
    except Empty:
        return None

def reset() -> None:
    """
    Clear transient ASR state so a new turn starts cleanly.
    (Keeps mic stream & ring buffer alive.)
    """
    global _last_partial_text, _last_partial_emit_ms
    _last_partial_text = ""
    _last_partial_emit_ms = 0
    # Drain result queue
    try:
        while True:
            _ = _result_q.get_nowait()
    except Empty:
        pass

# ---- pause controls (controller uses these) ----
def pause(flag: bool) -> None:
    """
    Mute/unmute ASR uplink + suppress emissions while keeping mic/ring running.
    When True: VAP continues (ring fills), AssemblyAI upload & events are muted.
    """
    global _ASR_PAUSED
    _ASR_PAUSED = bool(flag)

def is_paused() -> bool:
    return bool(_ASR_PAUSED)

# =============================================================================
# VAP support: mic tail at SAMPLE_RATE, int16 mono
# =============================================================================
def get_user_audio(seconds: float) -> np.ndarray:
    want = max(0.01, float(seconds))
    want_samples = int(min(_RING_MAX_SAMPLES, round(want * _RING_SR)))
    with _ring_lock:
        if _ring_len_samples <= 0:
            return np.zeros(int(_RING_SR * want), dtype=np.int16)
        collected = []
        acc = 0
        for blk in reversed(_ring):
            collected.append(blk)
            acc += blk.size
            if acc >= want_samples:
                break
        if not collected:
            return np.zeros(int(_RING_SR * want), dtype=np.int16)
        tail = np.concatenate(list(reversed(collected)), axis=0)
        if tail.size > want_samples:
            tail = tail[-want_samples:]
    return tail
