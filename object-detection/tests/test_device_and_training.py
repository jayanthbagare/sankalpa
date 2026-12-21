"""Unit tests for hardware-portable device selection and dataset/training helpers."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import src.device_utils as device_utils
from training.prepare_datasets import (
    CUSTOM_TRAIN_CLASSES,
    WRITING_TOOLS_CLASSES,
    _clamp_yolo_box,
    _collect_external_yolo_samples,
)


def test_device_detection_prefers_cuda_rocm_mps_cpu(monkeypatch) -> None:
    # 1. Simulated NVIDIA RTX 3050 4 GB CUDA
    fake_cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda idx: "NVIDIA GeForce RTX 3050 Laptop GPU",
        get_device_properties=lambda idx: SimpleNamespace(total_memory=4 * (1024 ** 3)),
    )
    fake_torch = SimpleNamespace(
        cuda=fake_cuda,
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch)
    info = device_utils.detect_compute_device("auto")
    assert (info.device, info.backend, info.vram_gb, info.is_gpu) == ("cuda:0", "cuda", 4.0, True)
    prof = device_utils.recommend_training_profile(info)
    assert (prof.batch, prof.imgsz, prof.amp) == (8, 640, True)

    # 2. Simulated 12 GB NVIDIA GPU scales batch size automatically
    fake_cuda_12g = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_name=lambda idx: "NVIDIA RTX 3060 12GB",
        get_device_properties=lambda idx: SimpleNamespace(total_memory=12 * (1024 ** 3)),
    )
    fake_torch_12g = SimpleNamespace(cuda=fake_cuda_12g, version=SimpleNamespace(hip=None), backends=fake_torch.backends)
    monkeypatch.setattr(device_utils, "torch", fake_torch_12g)
    prof12 = device_utils.recommend_training_profile(device_utils.detect_compute_device("auto"))
    assert prof12.batch == 32 and prof12.amp is True

    # 3. Simulated Linux AMD ROCm GPU
    fake_torch_rocm = SimpleNamespace(
        cuda=SimpleNamespace(
            is_available=lambda: True,
            device_count=lambda: 1,
            get_device_name=lambda idx: "AMD Radeon RX 7700 XT",
            get_device_properties=lambda idx: SimpleNamespace(total_memory=8 * (1024 ** 3)),
        ),
        version=SimpleNamespace(hip="6.2.0"),
        backends=fake_torch.backends,
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_rocm)
    rocm_info = device_utils.detect_compute_device("auto")
    assert rocm_info.backend == "rocm" and rocm_info.is_gpu is True
    assert device_utils.recommend_training_profile(rocm_info).batch == 16

    # 4. Simulated Apple Silicon MPS
    fake_torch_mps = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_mps)
    mps_info = device_utils.detect_compute_device("auto")
    assert (mps_info.device, mps_info.backend, mps_info.is_gpu) == ("mps", "mps", True)
    assert device_utils.recommend_training_profile(mps_info).batch == 12

    # 5. CPU-only fallback + graceful fallback when GPU is requested explicitly on CPU machine
    fake_torch_cpu = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_cpu)
    cpu_info = device_utils.detect_compute_device("auto")
    assert (cpu_info.device, cpu_info.is_gpu) == ("cpu", False)
    cpu_prof = device_utils.recommend_training_profile(cpu_info)
    assert (cpu_prof.batch, cpu_prof.imgsz, cpu_prof.amp) == (4, 416, False)
    warn_info = device_utils.detect_compute_device("cuda:0")
    assert warn_info.device == "cpu" and "unavailable" in warn_info.warning.lower()


def test_training_profile_honors_user_overrides(monkeypatch) -> None:
    fake_torch_cpu = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
        version=SimpleNamespace(hip=None),
        backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
    )
    monkeypatch.setattr(device_utils, "torch", fake_torch_cpu)
    info = device_utils.detect_compute_device("cpu")
    prof = device_utils.recommend_training_profile(
        info,
        batch_override=10,
        imgsz_override=512,
        workers_override=2,
        amp_override=True,
    )
    assert (prof.batch, prof.imgsz, prof.workers, prof.amp) == (10, 512, 2, True)


def test_dataset_classes_and_box_clamping() -> None:
    for req in ("pen", "pencil", "keys", "wallet", "glasses", "headphones"):
        assert req in CUSTOM_TRAIN_CLASSES
    assert WRITING_TOOLS_CLASSES == ("pen", "pencil", "marker")
    assert _clamp_yolo_box(0.5, 0.5, 0.4, 0.2) == pytest.approx((0.5, 0.5, 0.4, 0.2))
    clamped = _clamp_yolo_box(-0.05, 0.5, 0.2, 0.2)
    assert clamped is not None and 0.0 <= clamped[0] <= 1.0
    assert _clamp_yolo_box(0.5, 0.5, 0.0005, 0.5) is None


def test_boost_pen_pencil_supports_three_class_writing_tools(tmp_path) -> None:
    from training.boost_pen_pencil import generate_pen_pencil_crops

    ds = tmp_path / "wt"
    (ds / "images" / "train").mkdir(parents=True)
    (ds / "labels" / "train").mkdir(parents=True)
    (ds / "data.yaml").write_text("nc: 3\nnames:\n  0: pen\n  1: pencil\n  2: marker\n", encoding="utf-8")

    img = np.full((320, 320, 3), 180, dtype=np.uint8)
    img[110:210, 148:172] = (20, 20, 210)  # small vertical marker
    cv2.imwrite(str(ds / "images" / "train" / "sample_m.jpg"), img)
    (ds / "labels" / "train" / "sample_m.txt").write_text("2 0.500000 0.500000 0.075000 0.312500\n", encoding="utf-8")

    created = generate_pen_pencil_crops(ds, seed=7, max_crops_per_image=1)
    assert created >= 2
    assert (ds / "images" / "train" / "pencrop_sample_m_0.jpg").is_file()
    assert (ds / "images" / "train" / "penrot_sample_m_0.jpg").is_file()


def test_external_yolo_collector_maps_stationery_names(tmp_path) -> None:
    ext_root = tmp_path / "ext"
    (ext_root / "train" / "images").mkdir(parents=True)
    (ext_root / "train" / "labels").mkdir(parents=True)
    (ext_root / "valid" / "images").mkdir(parents=True)
    (ext_root / "valid" / "labels").mkdir(parents=True)
    (ext_root / "data.yaml").write_text(
        "names: ['Coloured Pencil', 'Highlighter Pen', 'Pen']\nnc: 3\n",
        encoding="utf-8",
    )
    (ext_root / "train" / "images" / "sample_a.jpg").write_bytes(b"fake")
    (ext_root / "train" / "labels" / "sample_a.txt").write_text(
        "0 0.5 0.5 0.2 0.7\n1 0.2 0.5 0.1 0.5\n2 0.8 0.5 0.1 0.6\n",
        encoding="utf-8",
    )
    (ext_root / "valid" / "images" / "sample_b.jpg").write_bytes(b"fake")
    (ext_root / "valid" / "labels" / "sample_b.txt").write_text("1 0.5 0.5 0.3 0.2\n", encoding="utf-8")

    items = _collect_external_yolo_samples(ext_root, target_classes=WRITING_TOOLS_CLASSES)
    assert len(items) == 2
    by_split = {it["fixed_split"]: it for it in items}
    # External Coloured Pencil (0) -> pencil (1), Highlighter Pen (1) -> marker (2), Pen (2) -> pen (0)
    assert [cid for cid, _ in by_split["train"]["boxes"]] == [1, 2, 0]
    assert [cid for cid, _ in by_split["val"]["boxes"]] == [2]
