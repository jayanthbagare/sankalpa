"""Tests for CLI options, config defaults, and module import integrity."""

import importlib

import config
import main


def test_cli_parses_all_practical_options() -> None:
    parser = main.build_parser()
    args = parser.parse_args(
        [
            "--camera", "1",
            "--width", "640",
            "--height", "480",
            "--model", "custom.pt",
            "--custom-model", "models/my_best.pt",
            "--detector-mode", "hybrid",
            "--device", "cpu",
            "--custom-conf", "0.30",
            "--imgsz", "320",
            "--conf", "0.35",
            "--hand-conf", "0.60",
            "--hold-threshold", "70",
            "--hold-norm", "0.42",
            "--mic-index", "2",
            "--no-voice",
            "--no-color",
            "--fullscreen",
            "--classes", "pen", "cup",
        ]
    )
    assert args.camera == 1
    assert (args.width, args.height) == (640, 480)
    assert args.model == "custom.pt"
    assert str(args.custom_model).replace("\\", "/") == "models/my_best.pt"
    assert args.detector_mode == "hybrid"
    assert args.device == "cpu"
    assert args.custom_conf == 0.30
    assert args.imgsz == 320
    assert args.conf == 0.35
    assert args.hand_conf == 0.60
    assert args.hold_threshold == 70.0
    assert args.hold_norm == 0.42
    assert args.mic_index == 2
    assert args.no_voice is True
    assert args.no_color is True
    assert args.fullscreen is True
    assert args.classes == ["pen", "cup"]


def test_cli_rejects_invalid_bounds() -> None:
    assert main.main(["--conf", "1.5"]) == 2
    assert main.main(["--custom-conf", "0.01"]) == 2
    assert main.main(["--hand-conf", "0.01"]) == 2
    assert main.main(["--imgsz", "64"]) == 2
    assert main.main(["--hold-norm", "-1"]) == 2


def test_all_modules_import_and_app_config_valid() -> None:
    modules = (
        "config",
        "main",
        "src.application",
        "src.camera",
        "src.color_detector",
        "src.detector",
        "src.device_utils",
        "src.hand_detector",
        "src.holding_logic",
        "src.speech_output",
        "src.vision_bridge",
        "src.voice_assistant",
    )
    for mod in modules:
        importlib.import_module(mod)

    cfg = config.AppConfig()
    assert "pen" in cfg.target_classes
    assert 0.05 <= cfg.confidence_threshold <= 0.95
    assert cfg.holding_norm_threshold > 0


def test_main_startup_wires_app_config_cleanly(monkeypatch) -> None:
    captured = {}

    class _FakeApp:
        def __init__(self, cfg) -> None:
            captured["cfg"] = cfg

        def run(self) -> int:
            return 0

    monkeypatch.setattr(main, "ObjectDetectionApp", _FakeApp)
    rc = main.main(["--no-voice", "--no-small-roi", "--voice-lang", "en-IN"])
    assert rc == 0
    assert captured["cfg"].voice_enabled_on_start is False
    assert captured["cfg"].enable_small_hand_roi is False
    assert captured["cfg"].voice_language == "en-IN"


def test_cli_video_and_upload_options(tmp_path, monkeypatch) -> None:
    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(b"placeholder")

    parser = main.build_parser()
    args = parser.parse_args(["--video", str(video_file), "--no-loop"])
    assert args.video == video_file
    assert args.no_loop is True

    args_upload = parser.parse_args(["--upload"])
    assert args_upload.upload is True

    # Missing --video file exits cleanly with code 2
    assert main.main(["--video", str(tmp_path / "missing.mp4")]) == 2

    # Canceled file picker exits with code 0 without launching app
    monkeypatch.setattr(main, "pick_video_file", lambda: None)
    assert main.main(["--upload"]) == 0

    captured = {}

    class _FakeApp:
        def __init__(self, cfg) -> None:
            captured["cfg"] = cfg

        def run(self) -> int:
            return 0

    monkeypatch.setattr(main, "ObjectDetectionApp", _FakeApp)
    monkeypatch.setattr(main, "pick_video_file", lambda: video_file)
    assert main.main(["--upload", "--no-loop"]) == 0
    assert captured["cfg"].video_path == video_file
    assert captured["cfg"].loop_video is False


def test_webcam_stream_reads_loops_and_restarts_video_file(tmp_path) -> None:
    import cv2
    import numpy as np
    from src.camera import CameraError, WebcamStream

    missing = WebcamStream(video_path=tmp_path / "nope.avi")
    try:
        missing.open()
        raise AssertionError("Expected CameraError for missing video")
    except CameraError:
        pass

    video_path = tmp_path / "items.avi"
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 15.0, (160, 120))
    assert writer.isOpened()
    try:
        for i in range(4):
            frame = np.full((120, 160, 3), 40 + i * 30, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()

    with WebcamStream(video_path=video_path, loop_video=False) as stream:
        assert stream.is_video_file is True
        assert (stream.actual_width, stream.actual_height) == (160, 120)
        frames = []
        while True:
            ok, fr = stream.read_frame()
            if not ok:
                break
            frames.append(fr)
        assert len(frames) == 4
        assert stream.ended is True

        stream.restart()
        assert stream.ended is False
        ok_again, fr0 = stream.read_frame()
        assert ok_again is True and fr0 is not None and fr0.shape == (120, 160, 3)

    with WebcamStream(video_path=video_path, loop_video=True) as looping:
        seen = [looping.read_frame() for _ in range(5)]
        assert all(ok and fr is not None for ok, fr in seen)
        assert looping.looped_this_read is True
