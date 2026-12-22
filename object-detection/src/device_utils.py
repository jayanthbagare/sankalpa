"""Portable compute-device discovery and VRAM-aware training defaults.

Supports NVIDIA CUDA, AMD ROCm (exposed via PyTorch's CUDA backend on Linux),
Apple Silicon MPS, optional Intel XPU, and CPU-only systems without tying the
application or training pipeline to a specific GPU model or CUDA toolkit version.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import platform
from typing import Any, Optional

try:
    import torch
except ImportError:  # pragma: no cover - graceful CPU/fallback when torch unavailable
    torch = None  # type: ignore[assignment]


@dataclass(frozen=True)
class DeviceInfo:
    """Resolved compute device metadata for inference and training."""

    device: str          # Ultralytics/PyTorch target string: "cuda:0", "mps", "xpu", or "cpu"
    backend: str         # "cuda" | "rocm" | "mps" | "xpu" | "cpu"
    name: str            # Human-readable device description
    vram_gb: Optional[float] = None
    is_gpu: bool = False
    warning: str = ""


@dataclass(frozen=True)
class TrainingProfile:
    """Hardware-scaled training hyperparameters with optional overrides."""

    device: str
    backend: str
    batch: int
    imgsz: int
    workers: int
    amp: bool
    cache: bool = False


def _cuda_backend_kind() -> str:
    """Distinguish NVIDIA CUDA from AMD ROCm builds exposed through torch.cuda."""
    if torch is not None and getattr(getattr(torch, "version", None), "hip", None):
        return "rocm"
    return "cuda"


def _query_cuda_device(index: int = 0) -> DeviceInfo:
    assert torch is not None
    backend = _cuda_backend_kind()
    try:
        name = str(torch.cuda.get_device_name(index))
    except Exception:
        name = f"{backend.upper()} device {index}"
    vram_gb: Optional[float] = None
    try:
        props = torch.cuda.get_device_properties(index)
        total_mem = float(getattr(props, "total_memory", 0) or 0)
        if total_mem > 0:
            vram_gb = round(total_mem / (1024.0 ** 3), 2)
    except Exception:
        vram_gb = None
    return DeviceInfo(
        device=f"cuda:{index}",
        backend=backend,
        name=name,
        vram_gb=vram_gb,
        is_gpu=True,
    )


def detect_compute_device(requested: Optional[str] = "auto") -> DeviceInfo:
    """Resolve the best supported compute device honoring explicit overrides safely.

    Accepts `"auto"`, `"cpu"`, `"mps"`, `"xpu"`, `"gpu"`, `"cuda"`, `"cuda:N"`, or an
    integer GPU index like `"0"`. Falls back to `"cpu"` with an explanatory warning if
    a requested accelerator is unavailable.
    """
    req = (requested or "auto").strip().lower()
    if req in {"", "auto"}:
        if torch is not None:
            try:
                if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                    return _query_cuda_device(0)
            except Exception:
                pass
            try:
                mps = getattr(torch.backends, "mps", None)
                if mps is not None and mps.is_available():
                    return DeviceInfo(
                        device="mps",
                        backend="mps",
                        name="Apple Silicon MPS",
                        vram_gb=None,
                        is_gpu=True,
                    )
            except Exception:
                pass
            try:
                xpu = getattr(torch, "xpu", None)
                if xpu is not None and xpu.is_available():
                    return DeviceInfo(
                        device="xpu",
                        backend="xpu",
                        name="Intel XPU",
                        vram_gb=None,
                        is_gpu=True,
                    )
            except Exception:
                pass
        return DeviceInfo(device="cpu", backend="cpu", name=platform.processor() or "CPU", is_gpu=False)

    if req == "cpu":
        return DeviceInfo(device="cpu", backend="cpu", name=platform.processor() or "CPU", is_gpu=False)

    if req == "mps":
        mps = getattr(torch.backends, "mps", None) if torch is not None else None
        if mps is not None and mps.is_available():
            return DeviceInfo(device="mps", backend="mps", name="Apple Silicon MPS", is_gpu=True)
        fallback = detect_compute_device("cpu")
        return DeviceInfo(
            device=fallback.device,
            backend=fallback.backend,
            name=fallback.name,
            is_gpu=False,
            warning="Apple Silicon MPS requested but unavailable; falling back to CPU.",
        )

    if req == "xpu":
        xpu = getattr(torch, "xpu", None) if torch is not None else None
        if xpu is not None and xpu.is_available():
            return DeviceInfo(device="xpu", backend="xpu", name="Intel XPU", is_gpu=True)
        fallback = detect_compute_device("cpu")
        return DeviceInfo(
            device=fallback.device,
            backend=fallback.backend,
            name=fallback.name,
            is_gpu=False,
            warning="Intel XPU requested but unavailable; falling back to CPU.",
        )

    # CUDA / ROCm index parsing ("gpu", "cuda", "cuda:0", "0", ...)
    if req in {"gpu", "cuda"} or req.startswith("cuda:") or req.isdigit():
        idx = 0
        if req.isdigit():
            idx = int(req)
        elif req.startswith("cuda:"):
            suffix = req.split(":", 1)[1]
            if suffix.isdigit():
                idx = int(suffix)
        if torch is not None and torch.cuda.is_available():
            count = torch.cuda.device_count()
            if 0 <= idx < count:
                return _query_cuda_device(idx)
            if count > 0:
                info = _query_cuda_device(0)
                return DeviceInfo(
                    device=info.device,
                    backend=info.backend,
                    name=info.name,
                    vram_gb=info.vram_gb,
                    is_gpu=True,
                    warning=f"GPU index {idx} unavailable ({count} found); using cuda:0.",
                )
        fallback = detect_compute_device("cpu")
        return DeviceInfo(
            device=fallback.device,
            backend=fallback.backend,
            name=fallback.name,
            is_gpu=False,
            warning=f"Requested GPU '{requested}' unavailable in current PyTorch build; using CPU.",
        )

    # Unknown custom device string: pass through if non-empty, or CPU fallback
    return DeviceInfo(device=req, backend="custom", name=req, is_gpu=False)


def _safe_default_workers(max_cap: int = 8) -> int:
    cpus = os.cpu_count() or 2
    # Windows spawn-based DataLoader uses extra RAM per worker; cap slightly lower cleanly.
    os_cap = min(max_cap, 4) if platform.system() == "Windows" else max_cap
    return max(1, min(os_cap, max(2, cpus // 2)))


def recommend_training_profile(
    device_info: DeviceInfo,
    batch_override: Optional[int] = None,
    imgsz_override: Optional[int] = None,
    workers_override: Optional[int] = None,
    amp_override: Optional[bool] = None,
) -> TrainingProfile:
    """Choose conservative VRAM- and backend-scaled defaults, allowing CLI overrides."""
    if device_info.backend in {"cuda", "rocm"}:
        vram = device_info.vram_gb
        if vram is not None and vram <= 4.5:
            batch, imgsz, workers = 8, 640, _safe_default_workers(4)
        elif vram is not None and vram <= 8.5:
            batch, imgsz, workers = 16, 640, _safe_default_workers(6)
        elif vram is not None and vram > 8.5:
            batch, imgsz, workers = 32, 640, _safe_default_workers(8)
        else:
            batch, imgsz, workers = 8, 640, _safe_default_workers(4)
        amp = device_info.backend == "cuda"
    elif device_info.backend == "mps":
        batch, imgsz, workers, amp = 12, 640, _safe_default_workers(4), False
    elif device_info.backend == "xpu":
        batch, imgsz, workers, amp = 8, 640, _safe_default_workers(4), True
    else:
        batch, imgsz, workers, amp = 4, 416, _safe_default_workers(4), False

    return TrainingProfile(
        device=device_info.device,
        backend=device_info.backend,
        batch=batch_override if batch_override is not None and batch_override > 0 else batch,
        imgsz=imgsz_override if imgsz_override is not None and imgsz_override >= 160 else imgsz,
        workers=workers_override if workers_override is not None and workers_override >= 0 else workers,
        amp=amp if amp_override is None else bool(amp_override),
        cache=False,
    )


def clear_device_cache(device_info: Optional[DeviceInfo] = None) -> None:
    """Optionally release cached accelerator memory when GPU execution is active."""
    if torch is None:
        return
    try:
        if (device_info is None or device_info.backend in {"cuda", "rocm"}) and torch.cuda.is_available():
            torch.cuda.empty_cache()
        mps = getattr(torch, "mps", None)
        if mps is not None and hasattr(mps, "empty_cache"):
            mps.empty_cache()
    except Exception:
        pass
