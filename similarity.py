"""
similarity.py — fast, minimal sentence similarity for ASR partials
-------------------------------------------------------------------
Public API
----------
- compute_similarity(a: str, b: str) -> float in [0, 1]
- is_repeat(new_text: str, threshold: float = 0.8) -> bool
- reset_similarity_memory() -> None
- reset_memory() -> None                # alias (doc/API consistency)
- warm_up_similarity() -> bool
- backend_info() -> dict
"""

from __future__ import annotations
from typing import Optional
from collections import OrderedDict
from pathlib import Path
import os
import re
import numpy as _np

# =============================================================================
# ---- optional config imports with sane defaults ----
# =============================================================================
try:
    import config as _cfg  # type: ignore
except Exception:
    _cfg = None  # allow module to run without config

TORCH_DEVICE   = getattr(_cfg, "TORCH_DEVICE", "cpu")
USE_ONNX       = bool(getattr(_cfg, "USE_ONNX", True))
ROOT_DIR       = Path(getattr(_cfg, "ROOT_DIR", Path(__file__).resolve().parents[1]))
ORT_PROVIDERS  = getattr(_cfg, "ORT_PROVIDERS", ["CPUExecutionProvider"])

# threads: adapt to CPU count if not overridden
SIM_THREADS    = int(getattr(_cfg, "SIM_THREADS", min(6, max(1, os.cpu_count() or 4))))
# max token length (truncate long partials for speed)
SIM_MAX_LENGTH = int(getattr(_cfg, "SIM_MAX_LENGTH", 128))

# =============================================================================
# ---- Backend / device settings ----
# =============================================================================
SIM_BACKEND = "onnx" if USE_ONNX else "torch"

# =============================================================================
# ---- Model paths ----
# =============================================================================
_MODEL_ID  = "sentence-transformers/all-MiniLM-L6-v2"
_ONNX_DIR  = Path(ROOT_DIR) / "onnx" / "all-MiniLM-L6-v2"
_ONNX_PATH = _ONNX_DIR / "model.onnx"

# =============================================================================
# ---- State variables ----
# =============================================================================
_backend: Optional[str] = None       # "onnx" | "torch" | None
_model = None                        # onnxruntime.InferenceSession | SentenceTransformer | None
_tokenizer_onnx = None               # transformers.AutoTokenizer | None
_ort = None                          # onnxruntime module | None
_providers_selected = None           # list[str] | None

# torch is optional — we won't import globally; only inside _ensure_backend if needed

# =============================================================================
# ---- Text normalization ----
# =============================================================================
_ws_re = re.compile(r"\s+")

def _norm(s: str) -> str:
    return _ws_re.sub(" ", (s or "").strip())

# =============================================================================
# ---- Memory & cache ----
# =============================================================================
_last_utterance: Optional[str] = None
_MAX_CACHE = 512
_embed_cache: "OrderedDict[str, _np.ndarray]" = OrderedDict()

# =============================================================================
# ---- Cheap similarity heuristics ----
# =============================================================================
_CONJ_END = {
    "and","but","or","so","because",
    "however","therefore","moreover",
    "also","still","yet","well","ok","okay","anyway","now"
}
_WEAK_TAIL = ",;:…"

def _strip_weak_tail(s: str) -> str:
    return s[:-1] if s and s[-1] in _WEAK_TAIL else s

def _cheap_similarity(a: str, b: str) -> Optional[float]:
    a = _strip_weak_tail(_norm(a))
    b = _strip_weak_tail(_norm(b))
    if not a or not b:
        return 0.0

    at = a.lower().split()
    bt = b.lower().split()

    if at and at[-1] in _CONJ_END: return 0.0
    if bt and bt[-1] in _CONJ_END: return 0.0

    if a == b: return 1.0
    if min(len(a), len(b)) < 4: return 0.0

    if a.startswith(b) or b.startswith(a):
        shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
        if len(shorter) / max(1, len(longer)) >= 0.8:
            return 0.95

    if at and bt:
        sa, sb = set(at), set(bt)
        j = len(sa & sb) / len(sa | sb)
        if j >= 0.95: return 0.95
        if j <= 0.10: return 0.0

    return None

# =============================================================================
# ---- NumPy helpers (to keep ONNX path torch-free) ----
# =============================================================================
def _np_l2_normalize(x: _np.ndarray, axis: int = -1, eps: float = 1e-12) -> _np.ndarray:
    n = _np.linalg.norm(x, ord=2, axis=axis, keepdims=True)
    return x / _np.maximum(n, eps)

def _cos_sim_np(a: _np.ndarray, b: _np.ndarray) -> float:
    # assumes both are L2-normalized
    return float(_np.clip(float(_np.dot(a, b)), 0.0, 1.0))

# =============================================================================
# ---- Backend init ----
# =============================================================================
def _ensure_backend():
    """
    Initialize backend once.
    Preference:
      1) ONNX if SIM_BACKEND == 'onnx'
      2) Torch (sentence-transformers)
    Safe: never raises; falls back by setting _backend and _model appropriately.
    """
    global _backend, _model, _tokenizer_onnx, _ort, _providers_selected
    if _backend is not None:
        return

    # Try ONNX first if requested
    if SIM_BACKEND == "onnx":
        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer as _AT

            _ort = ort
            avail = set(ort.get_available_providers())
            want = [p for p in ORT_PROVIDERS if p in avail] or ["CPUExecutionProvider"]

            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = SIM_THREADS
            so.inter_op_num_threads = SIM_THREADS

            if not _ONNX_PATH.exists():
                raise FileNotFoundError(f"ONNX model not found at {_ONNX_PATH}")

            _model = ort.InferenceSession(str(_ONNX_PATH), sess_options=so, providers=want)
            _providers_selected = want

            # tokenizer dir may or may not exist locally; fallback to hub id
            tok_src = _ONNX_DIR if (_ONNX_DIR / "tokenizer.json").exists() else _MODEL_ID
            _tokenizer_onnx = _AT.from_pretrained(tok_src)

            _backend = "onnx"
            return
        except Exception:
            # fall through to torch
            _backend = None

    # Torch (sentence-transformers)
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        _model = SentenceTransformer(_MODEL_ID, device=TORCH_DEVICE)
        _backend = "torch"
    except Exception:
        _model = None
        _backend = "torch"  # mark as torch so info() is consistent, even if model is None

# =============================================================================
# ---- Embedding helpers ----
# =============================================================================
def _embed_onnx(texts):
    """
    Return L2-normalized NumPy embeddings (B, H) using ONNXRuntime + tokenizer.
    Torch-free path.
    """
    # Try tokenizer outputs as NumPy; some versions only support 'pt', so guard.
    enc = _tokenizer_onnx(
        texts, return_tensors="np", padding=True, truncation=True, max_length=SIM_MAX_LENGTH
    )
    if not isinstance(enc.get("input_ids"), _np.ndarray):
        enc = _tokenizer_onnx(
            texts, return_tensors="pt", padding=True, truncation=True, max_length=SIM_MAX_LENGTH
        )
        input_ids = enc["input_ids"].cpu().numpy()
        attn_mask = enc["attention_mask"].cpu().numpy()
    else:
        input_ids = enc["input_ids"]
        attn_mask = enc["attention_mask"]

    outs = _model.run(
        ["last_hidden_state"],
        {"input_ids": input_ids, "attention_mask": attn_mask}
    )[0]  # (B, T, H)

    mask = attn_mask[..., None]                 # (B, T, 1)
    summed = (outs * mask).sum(axis=1)          # (B, H)
    denom = _np.maximum(mask.sum(axis=1), 1.0)  # (B, 1)
    mean = summed / denom                       # (B, H)
    emb = _np.asarray(_np_l2_normalize(mean, axis=1))  # L2-normalized
    return emb

def _embed_torch(texts):
    """
    Return L2-normalized NumPy embeddings (B, H) using sentence-transformers.
    """
    E = _model.encode(
        texts,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
        truncation=True,
        max_length=SIM_MAX_LENGTH
    )
    # ensure numpy
    return E.detach().cpu().numpy() if hasattr(E, "detach") else _np.asarray(E)

def _encode_single(t: str):
    if _backend == "onnx":
        return _embed_onnx([t])[0]
    return _embed_torch([t])[0]

def _get_embed(text: str):
    t = _norm(text)
    if not t:
        return None
    if t in _embed_cache:
        _embed_cache.move_to_end(t)
        return _embed_cache[t]
    _ensure_backend()
    if _model is None:
        return None
    emb = _encode_single(t)
    _embed_cache[t] = emb
    if len(_embed_cache) > _MAX_CACHE:
        _embed_cache.popitem(last=False)
    return emb

# =============================================================================
# ---- Public API ----
# =============================================================================
def compute_similarity(a: str, b: str) -> float:
    cheap = _cheap_similarity(a, b)
    if cheap is not None:
        return float(max(0.0, min(1.0, cheap)))
    ea, eb = _get_embed(a), _get_embed(b)
    if ea is None or eb is None:
        return 0.0
    # ea, eb are L2-normalized NumPy vectors
    return _cos_sim_np(ea, eb)

def is_repeat(utterance: str, threshold: float = 0.8) -> bool:
    global _last_utterance
    u = _norm(utterance)
    if not u:
        return False
    if _last_utterance is None:
        _last_utterance = u
        return False
    cheap = _cheap_similarity(_last_utterance, u)
    sim = compute_similarity(_last_utterance, u) if cheap is None else float(cheap)
    if sim >= threshold:
        return True
    _last_utterance = u
    return False

def reset_similarity_memory() -> None:
    global _last_utterance, _embed_cache
    _last_utterance = None
    _embed_cache.clear()

def reset_memory() -> None:
    reset_similarity_memory()

def warm_up_similarity() -> bool:
    _ensure_backend()
    _ = _get_embed("warmup one")
    _ = _get_embed("warmup two")
    return True

def backend_info() -> dict:
    _ensure_backend()
    info = {"backend": _backend, "sim_threads": SIM_THREADS}
    if _backend == "onnx":
        info["providers_selected"] = list(_providers_selected or [])
        info["onnx_path"] = str(_ONNX_PATH)
    else:
        info["torch_device"] = str(TORCH_DEVICE or "cpu")
    return info
