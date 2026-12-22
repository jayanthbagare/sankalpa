"""Entry point for the Real-Time Voice-Controlled Object Detection System."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import List, Optional

from config import AppConfig, DEFAULT_TARGET_CLASSES
from src.application import ObjectDetectionApp
from src.camera import CameraError, pick_video_file


def build_parser() -> argparse.ArgumentParser:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(
        description="Real-time webcam object & hand-holding detection with voice Q&A."
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=defaults.camera_index,
        help=f"OpenCV webcam index (default: {defaults.camera_index}).",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=defaults.video_path,
        help="Optional video file path (.mp4, .avi, .mov, .mkv, .webm) to analyze instead of live webcam.",
    )
    parser.add_argument(
        "--upload",
        "--pick-video",
        dest="upload",
        action="store_true",
        help="Open a file picker dialog to select/upload a video file instead of using the webcam.",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Do not loop a --video/--upload file at the end (pause on the last frame instead).",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=defaults.frame_width,
        help=f"Requested webcam capture width in pixels (default: {defaults.frame_width}).",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=defaults.frame_height,
        help=f"Requested webcam capture height in pixels (default: {defaults.frame_height}).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=defaults.yolo_model_name,
        help=f"YOLO-World model filename or path (default: {defaults.yolo_model_name}).",
    )
    parser.add_argument(
        "--custom-model",
        type=Path,
        default=defaults.custom_model_path,
        help=f"Optional fine-tuned YOLO weights for hybrid/custom mode (default: {defaults.custom_model_path}).",
    )
    parser.add_argument(
        "--detector-mode",
        type=str,
        choices=("auto", "hybrid", "custom", "yolo-world"),
        default=defaults.detector_mode,
        help=f"Detection pipeline mode (default: {defaults.detector_mode}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=defaults.compute_device,
        help=f"Compute device ('auto', 'cpu', 'cuda:0', 'mps', 'xpu'; default: {defaults.compute_device}).",
    )
    parser.add_argument(
        "--custom-conf",
        type=float,
        default=defaults.custom_confidence_threshold,
        help=f"Custom trained YOLO confidence threshold between 0.05 and 0.95 (default: {defaults.custom_confidence_threshold}).",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=defaults.yolo_image_size,
        help=f"YOLO inference image size in pixels (default: {defaults.yolo_image_size}).",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=defaults.confidence_threshold,
        help=f"YOLO-World confidence threshold between 0.05 and 0.95 (default: {defaults.confidence_threshold}).",
    )
    parser.add_argument(
        "--hand-conf",
        type=float,
        default=defaults.min_hand_detection_confidence,
        help=f"MediaPipe minimum hand detection confidence (default: {defaults.min_hand_detection_confidence}).",
    )
    parser.add_argument(
        "--hold-threshold",
        type=float,
        default=defaults.holding_distance_threshold_px,
        help=f"Holding proximity sensitivity scale around baseline {defaults.holding_distance_threshold_px} (default: {defaults.holding_distance_threshold_px}).",
    )
    parser.add_argument(
        "--hold-norm",
        type=float,
        default=defaults.holding_norm_threshold,
        help=f"Resolution-independent hand-span normalized holding threshold (default: {defaults.holding_norm_threshold}).",
    )
    parser.add_argument(
        "--mic-index",
        type=int,
        default=defaults.voice_mic_device_index,
        help="Optional microphone device index for SpeechRecognition (default: OS default).",
    )
    parser.add_argument(
        "--voice-lang",
        type=str,
        default=defaults.voice_language,
        help=f"Google Speech Recognition language tag, e.g. en-US or en-IN (default: {defaults.voice_language}).",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Legacy flag retained for compatibility (voice input & answers are handled by Sankalpa).",
    )
    parser.add_argument(
        "--no-color",
        action="store_true",
        help="Disable per-object HSV color classification.",
    )
    parser.add_argument(
        "--no-small-roi",
        action="store_true",
        help="Disable dynamic zoomed hand-ROI pass for very small held objects.",
    )
    parser.add_argument(
        "--fullscreen",
        action="store_true",
        help="Start directly in full-screen display mode (press F anytime to toggle).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional custom list of object classes (defaults to broad everyday objects including pen).",
    )
    parser.add_argument(
        "--gemini-fallback",
        action="store_true",
        help="Enable optional Gemini NLU fallback when GEMINI_API_KEY is set for unusual phrasing.",
    )
    parser.add_argument(
        "--bridge-port",
        type=int,
        default=defaults.vision_bridge_port,
        help=f"Loopback TCP port for Sankalpa webcam bridge (default: {defaults.vision_bridge_port}).",
    )
    parser.add_argument(
        "--no-bridge",
        action="store_true",
        help="Disable the loopback webcam IPC bridge.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if not 0.05 <= args.conf <= 0.95 or not 0.05 <= args.custom_conf <= 0.95:
        print("[ERROR] --conf and --custom-conf must be between 0.05 and 0.95.", file=sys.stderr)
        return 2
    if not 0.05 <= args.hand_conf <= 0.95:
        print("[ERROR] --hand-conf must be between 0.05 and 0.95.", file=sys.stderr)
        return 2
    if args.width <= 0 or args.height <= 0:
        print("[ERROR] --width and --height must be positive integers.", file=sys.stderr)
        return 2
    if args.imgsz < 160:
        print("[ERROR] --imgsz must be at least 160.", file=sys.stderr)
        return 2
    if args.hold_threshold <= 0 or args.hold_norm <= 0:
        print("[ERROR] --hold-threshold and --hold-norm must be positive numbers.", file=sys.stderr)
        return 2
    if not 1 <= args.bridge_port <= 65535:
        print("[ERROR] --bridge-port must be between 1 and 65535.", file=sys.stderr)
        return 2

    video_path: Optional[Path] = args.video
    if video_path is not None:
        if not video_path.is_file():
            print(f"[ERROR] Video file not found: {video_path}", file=sys.stderr)
            return 2
    elif args.upload:
        try:
            video_path = pick_video_file()
        except CameraError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        if video_path is None:
            print("[INFO] Video selection canceled.")
            return 0

    cfg = AppConfig(
        camera_index=args.camera,
        video_path=video_path,
        loop_video=not args.no_loop,
        frame_width=args.width,
        frame_height=args.height,
        compute_device=args.device,
        detector_mode=args.detector_mode,
        custom_model_path=args.custom_model,
        custom_confidence_threshold=args.custom_conf,
        enable_small_hand_roi=not args.no_small_roi,
        yolo_model_name=args.model,
        yolo_image_size=args.imgsz,
        confidence_threshold=args.conf,
        min_hand_detection_confidence=args.hand_conf,
        holding_distance_threshold_px=args.hold_threshold,
        holding_norm_threshold=args.hold_norm,
        voice_mic_device_index=args.mic_index,
        voice_language=args.voice_lang,
        voice_enabled_on_start=False,
        enable_color_detection=not args.no_color,
        fullscreen=args.fullscreen,
        target_classes=tuple(args.classes) if args.classes else DEFAULT_TARGET_CLASSES,
        enable_gemini_fallback=args.gemini_fallback,
        enable_vision_bridge=not args.no_bridge,
        vision_bridge_port=args.bridge_port,
    )

    app = ObjectDetectionApp(cfg)
    return app.run()


if __name__ == "__main__":
    raise SystemExit(main())
