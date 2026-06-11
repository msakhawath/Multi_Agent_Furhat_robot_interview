"""
vap_module.py — Minimal VAP (Appendix-compatible, PT-enabled)

Backends (priority):
1) Torch on GPU (if CUDA & .pt available)
2) ONNX on CPU (if ONNX model path provided and loads)
3) Torch on CPU (if .pt available)
4) Heuristic fallback

Public API:
- warm_up(seconds=4.0) -> bool
- get_current(window_sec=0.24) -> dict:
  {
    "p_now_user": float,  "p_fut_user": float,
    "p_now_robot": float, "p_fut_robot": float,
    "user_is_speaking": bool,
    "ready": bool
  }
- backend_info() -> diagnostics
"""

from __future__ import annotations
from typing import Optional, Tuple, Dict
import time
import numpy as np

# ---------- project deps ----------
try:
    from asr_module import get_user_audio  # (seconds)-> np.int16 @16k mono (or (arr,sr))
except Exception:
    def get_user_audio(seconds: float = 0.24) -> np.ndarray:
        n = int(16000 * max(0.01, float(seconds)))
        return np.zeros(n, dtype=np.int16)

try:
    from tts_module import get_robot_audio  # (seconds)-> np.int16 @16k mono (or (arr,sr))
except Exception:
    def get_robot_audio(seconds: float = 0.24) -> np.ndarray:
        n = int(16000 * max(0.01, float(seconds)))
        return np.zeros(n, dtype=np.int16)

# ---------- optional backends ----------
_torch = None           # torch module or None
_ts = None              # TorchScript model (preferred for .pt) or None
_model_torch = None     # nn.Module if not TorchScript
_device = "cpu"         # "cuda" or "cpu"
_dtype = None           # torch dtype if torch available

_ort = None             # onnxruntime module or None
_ort_sess = None        # onnxruntime.InferenceSession or None

# ---------- config ----------
_SR = 16000
_MIN_WIN_SEC = 0.20
_MAX_WIN_SEC = 4.00
_RMS_THRESH = 0.010

# Paths / options
try:
    import config
    _TORCH_PT_PATH = getattr(
        config,
        "VAP_TORCH_PT_PATH",
        r"D:\Master_Thesis\furhat_robot\VoiceActivityProjection\example\VAP_3mmz3t0u_50Hz_ad20s_134-epoch9-val_2.56.pt"
    )
    # If your .pt is a state_dict (not TorchScript), set the class to load it:
    _TORCH_CLASS = getattr(config, "VAP_TORCH_CLASS", None)  # e.g., "vap.model:VapGPT"
    _USE_HALF    = bool(getattr(config, "VAP_TORCH_HALF", False))
    _TORCH_NUM_THREADS = int(getattr(config, "VAP_TORCH_NUM_THREADS", 2))

    _ONNX_PATH = getattr(config, "VAP_ONNX", r"D:\Master_Thesis\furhat_robot\onnx\vap.onnx")
    _ONNX_INTRA = getattr(config, "VAP_ONNX_INTRA", 2)
    _ONNX_INTER = getattr(config, "VAP_ONNX_INTER", 1)
    _ONNX_PROVIDERS = getattr(config, "VAP_ONNX_PROVIDERS", ["CPUExecutionProvider"])
except Exception:
    _TORCH_PT_PATH = r"D:\Master_Thesis\furhat_robot\VoiceActivityProjection\example\VAP_3mmz3t0u_50Hz_ad20s_134-epoch9-val_2.56.pt"
    _TORCH_CLASS = None
    _USE_HALF = False
    _TORCH_NUM_THREADS = 2

    _ONNX_PATH = r"D:\Master_Thesis\furhat_robot\onnx\vap.onnx"
    _ONNX_INTRA = 2
    _ONNX_INTER = 1
    _ONNX_PROVIDERS = ["CPUExecutionProvider"]

# ---------- module state ----------
_warmed = False
_forward_count = 0
_ready = False
_last_forward_ms = 0.0

# ===== utilities =====
def _to_float32_m1p1(x: np.ndarray) -> np.ndarray:
    if x is None or x.size == 0:
        return np.zeros(0, dtype=np.float32)
    if x.dtype == np.int16:
        return (x.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    return np.asarray(x, dtype=np.float32).clip(-1.0, 1.0)

def _right_align(sig: np.ndarray, target_len: int) -> np.ndarray:
    out = np.zeros(target_len, dtype=np.float32)
    n = int(sig.size)
    if n <= 0:
        return out
    if n >= target_len:
        return sig[-target_len:].astype(np.float32, copy=False)
    out[-n:] = sig.astype(np.float32, copy=False)
    return out

def _rms(sig: np.ndarray) -> float:
    if sig.size == 0:
        return 0.0
    s = sig.astype(np.float32, copy=False)
    return float(np.sqrt(np.mean(s * s)))

def _stack_stereo(user: np.ndarray, robot: np.ndarray, target_len: int) -> np.ndarray:
    u = _right_align(_to_float32_m1p1(user), target_len)
    r = _right_align(_to_float32_m1p1(robot), target_len)
    return np.stack([u, r], axis=0)[None, ...].astype(np.float32, copy=False)  # (1,2,N)

# ===== backend loaders =====
# ===== backend loaders =====
def _load_torch(force_reload: bool = False) -> None:
    """
    Prefer CUDA; load .pt via TorchScript. If TS load fails and class provided, load as state_dict.
    Idempotent: returns immediately if a model is already loaded, unless force_reload=True.
    """
    global _torch, _device, _dtype, _ts, _model_torch

    # --- If already loaded and not forcing, exit early ---
    if not force_reload and (_ts is not None or _model_torch is not None):
        return

    # --- Import torch (once) ---
    if _torch is None:
        try:
            import torch as th  # type: ignore
            _torch = th
        except Exception:
            _torch = None
            return

    # --- Threads (do once; safe to repeat) ---
    try:
        _torch.set_num_threads(int(_TORCH_NUM_THREADS or 1))
    except Exception:
        pass

    # --- Device / dtype ---
    _device = "cuda" if _torch.cuda.is_available() else "cpu"
    _dtype = _torch.float16 if (_device == "cuda" and _USE_HALF) else _torch.float32

    # --- Reset models if forcing reload ---
    if force_reload:
        _ts = None
        _model_torch = None

    # --- Try TorchScript first ---
    try:
        _ts = _torch.jit.load(_TORCH_PT_PATH, map_location=_device)
        _ts.eval()
        return
    except Exception:
        _ts = None  # not TorchScript

    # --- If not TorchScript, try state_dict with a class ---
    if _TORCH_CLASS is None:
        _model_torch = None
        return

    try:
        mod_name, cls_name = _TORCH_CLASS.split(":")
        mod = __import__(mod_name, fromlist=[cls_name])
        ModelClass = getattr(mod, cls_name)
        model = ModelClass()

        state = _torch.load(_TORCH_PT_PATH, map_location=_device)
        if isinstance(state, dict):
            state = state.get("state_dict", state.get("model", state))
        model.load_state_dict(state, strict=False)
        model.eval()
        model.to(_device, dtype=_dtype)

        # Torch-CPU speed-ups
        if _device == "cpu":
            try:
                from torch.ao.quantization import quantize_dynamic
                model = quantize_dynamic(
                    model,
                    { _torch.nn.Linear, _torch.nn.LSTM, _torch.nn.GRU },
                    dtype=_torch.qint8
                )
            except Exception:
                pass

        _model_torch = model
        _torch.set_grad_enabled(False)
    except Exception:
        _model_torch = None


def _load_onnx() -> None:
    global _ort, _ort_sess
    try:
        import onnxruntime as ort
        _ort = ort
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        try:
            so.intra_op_num_threads = int(_ONNX_INTRA)
            so.inter_op_num_threads = int(_ONNX_INTER)
        except Exception:
            pass
        providers = list(_ONNX_PROVIDERS or ["CPUExecutionProvider"])
        _ort_sess = ort.InferenceSession(str(_ONNX_PATH), sess_options=so, providers=providers)
    except Exception:
        _ort = None
        _ort_sess = None

# ===== warm-up =====
def warm_up(seconds: float = 4.0) -> bool:
    global _warmed, _forward_count, _ready, _torch
    _warmed = True
    _forward_count = 0
    _ready = False

    # 1) If GPU available → Torch (CUDA)
    try:
        if _torch is None:
            import torch as th  # type: ignore
            _torch = th
    except Exception:
        _torch = None

    if (_torch is not None) and _torch.cuda.is_available():
        _load_torch(force_reload=True)  # Torch on GPU
    else:
        # 2) CPU → try ONNX first
        _load_onnx()
        if _ort_sess is None:
            # 3) If ONNX missing → Torch FP32 on CPU
            _load_torch(force_reload=True)

    time.sleep(max(0.0, min(2.0, float(seconds) * 0.05)))
    return True


# ===== forward paths =====
def _crop_for_torch(xt):
    """Keep recent audio; mild pad/trim to avoid off-by-one in encoders."""
    if _torch is None:
        return xt
    # Aim ~2.0s @50Hz -> ~100 frames; keep simple to avoid overhead.
    hz = 50
    steps = 100
    extra = 1
    hop = max(1, int(round(_SR / float(hz))))
    target_samples = hop * (steps + extra)
    n = int(xt.shape[-1])
    if n < target_samples:
        pad = int(target_samples - n)
        xt = _torch.nn.functional.pad(xt, (pad, 0))
    elif n > target_samples:
        xt = xt[..., -target_samples:]
    return xt

def _forward_torch(x: np.ndarray) -> Tuple[float, float, float, float]:
    assert _torch is not None
    t0 = time.perf_counter()

    xt = _torch.from_numpy(x).to(device=_device, dtype=_dtype)  # (1,2,N)
    xt = _crop_for_torch(xt)

    with _torch.inference_mode():
        if _ts is not None:
            out = _ts(xt)
            # common TS returns: tuple(dict) or dict
            if isinstance(out, (tuple, list)) and len(out) >= 2:
                p_now, p_fut = out[0], out[1]
            elif isinstance(out, dict):
                p_now = out.get("p_now", out.get("now", None))
                p_fut = out.get("p_future", out.get("future", None))
                if p_now is None: p_now = out.get("out", None)
                if p_fut is None: p_fut = p_now
            else:
                p_now = p_fut = out
        else:
            out = _model_torch.probs(xt) if hasattr(_model_torch, "probs") else _model_torch(xt)
            p_now = out["p_now"]; p_fut = out["p_future"]

    # take last step if 3D
    if hasattr(p_now, "dim") and p_now.dim() == 3: p_now = p_now[:, -1, :]
    if hasattr(p_fut, "dim") and p_fut.dim() == 3: p_fut = p_fut[:, -1, :]

    # convert to floats
    pn_u = float(p_now[0, 0].item()); pn_r = float(p_now[0, 1].item())
    pf_u = float(p_fut[0, 0].item()); pf_r = float(p_fut[0, 1].item())

    # clamp
    pn_u = max(0.0, min(1.0, pn_u)); pn_r = max(0.0, min(1.0, pn_r))
    pf_u = max(0.0, min(1.0, pf_u)); pf_r = max(0.0, min(1.0, pf_r))

    global _last_forward_ms
    _last_forward_ms = (time.perf_counter() - t0) * 1000.0
    return pn_u, pf_u, pn_r, pf_r

def _forward_onnx(x: np.ndarray) -> Tuple[float, float, float, float]:
    assert _ort_sess is not None
    t0 = time.perf_counter()
    p_now, p_fut = _ort_sess.run(None, {"wave": x.astype(np.float32)})
    if p_now.ndim == 3: p_now = p_now[:, -1, :]
    if p_fut.ndim == 3: p_fut = p_fut[:, -1, :]
    pn_u = float(p_now[0, 0]); pn_r = float(p_now[0, 1])
    pf_u = float(p_fut[0, 0]); pf_r = float(p_fut[0, 1])

    pn_u = max(0.0, min(1.0, pn_u)); pn_r = max(0.0, min(1.0, pn_r))
    pf_u = max(0.0, min(1.0, pf_u)); pf_r = max(0.0, min(1.0, pf_r))

    global _last_forward_ms
    _last_forward_ms = (time.perf_counter() - t0) * 1000.0
    return pn_u, pf_u, pn_r, pf_r

def _forward_heuristic(x: np.ndarray) -> Tuple[float, float, float, float]:
    u = x[0, 0, :]
    r = x[0, 1, :]
    ru = _rms(u) + 1e-6
    rr = _rms(r) + 1e-6
    tot = ru + rr
    pu_now = float(ru / tot) if tot > 0 else 0.5
    pr_now = float(rr / tot) if tot > 0 else 0.5
    def smooth(p: float) -> float: return float(0.2 + 0.6 * p)
    pu_fut = smooth(pu_now); pr_fut = smooth(pr_now)

    global _last_forward_ms
    _last_forward_ms = 0.1
    return (min(1.0, max(0.0, pu_now)),
            min(1.0, max(0.0, pu_fut)),
            min(1.0, max(0.0, pr_now)),
            min(1.0, max(0.0, pr_fut)))

# ===== public API =====
def backend_info() -> Dict[str, str | float | bool]:
    return {
        "torch": bool(_torch is not None),
        "torch_ts": bool(_ts is not None),
        "torch_module": bool(_model_torch is not None),
        "device": _device,
        "onnx": bool(_ort_sess is not None),
        "ready": bool(_ready),
        "warmed": bool(_warmed),
        "last_forward_ms": round(float(_last_forward_ms), 2),
    }

def get_current(window_sec: float = 0.24) -> Dict[str, float | bool]:
    global _forward_count, _ready

    ctx = max(_MIN_WIN_SEC, min(_MAX_WIN_SEC, float(window_sec)))
    N = int(round(ctx * _SR))

    u_i16 = get_user_audio(ctx)
    r_i16 = get_robot_audio(ctx)
    if isinstance(u_i16, tuple): u_i16 = u_i16[0]
    if isinstance(r_i16, tuple): r_i16 = r_i16[0]

    x = _stack_stereo(u_i16, r_i16, N)
    user_gate = (_rms(x[0, 0, :]) > _RMS_THRESH)

    try:
        if (_torch is not None) and (_device == "cuda") and (_ts is not None or _model_torch is not None):
            pn_u, pf_u, pn_r, pf_r = _forward_torch(x)
        elif _ort_sess is not None:
            pn_u, pf_u, pn_r, pf_r = _forward_onnx(x)
        elif (_torch is not None) and (_ts is not None or _model_torch is not None):
            pn_u, pf_u, pn_r, pf_r = _forward_torch(x)
        else:
            pn_u, pf_u, pn_r, pf_r = _forward_heuristic(x)

        _forward_count += 1
        if _warmed and _forward_count >= 1:
            _ready = True
    except Exception:
        pn_u = pf_u = pn_r = pf_r = 0.5

    return {
        "p_now_user":  float(pn_u),
        "p_fut_user":  float(pf_u),
        "p_now_robot": float(pn_r),
        "p_fut_robot": float(pf_r),
        "user_is_speaking": bool(user_gate),
        "ready": bool(_ready),
    }
