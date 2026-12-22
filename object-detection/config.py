"""Configuration settings for the Real-Time Voice-Controlled Object Detection System."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Optional, Tuple


BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"


def ensure_runtime_dirs() -> Path:
    """Create local runtime directories (such as `models/`) if absent and return `MODELS_DIR`."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    return MODELS_DIR


def default_vision_bridge_port() -> int:
    """Return configured bridge port (`SANKALPA_VISION_PORT` env override or 47614)."""
    raw = os.environ.get("SANKALPA_VISION_PORT", "").strip()
    if raw.isdigit():
        val = int(raw)
        if 1 <= val <= 65535:
            return val
    return 47614


# Crisp, non-competing everyday vocabulary for fast & accurate YOLO-World detection.
# Keeping classes distinct avoids label flickering (e.g. pen vs knife/pencil/synonym spam);
# any missing item can still be added on demand via voice or --classes.
DEFAULT_TARGET_CLASSES: Tuple[str, ...] = (
    # Pens & desk objects
    "pen",
    "pencil",
    "marker",
    "highlighter",
    "notebook",
    "book",
    "paper",
    "scissors",
    "stapler",
    "eraser",
    "calculator",
    # Personal carry & eyewear
    "watch",
    "glasses",
    "keys",
    "wallet",
    "card",
    "coin",
    # Electronics & accessories
    "cell phone",
    "tablet",
    "laptop",
    "computer mouse",
    "keyboard",
    "monitor",
    "tv",
    "remote",
    "headphones",
    "earbuds",
    "speaker",
    "charger",
    "cable",
    "usb drive",
    "camera",
    "flashlight",
    # Drinkware & everyday items
    "bottle",
    "cup",
    "mug",
    "bowl",
    "plate",
    "spoon",
    "apple",
    "banana",
    "orange",
    # Bags & furniture / scene context
    "backpack",
    "handbag",
    "suitcase",
    "umbrella",
    "clock",
    "vase",
    "potted plant",
    "chair",
    "couch",
    "desk",
    "dining table",
    "bed",
    "person",
)


# Classes that represent people, large furniture, or background fixtures rather
# than handheld objects. They are still detected and counted in the scene, but
# excluded from being labeled as "held" simply because a hand overlaps them.
NON_HOLDABLE_CLASSES: frozenset[str] = frozenset(
    {
        "person",
        "chair",
        "couch",
        "sofa",
        "desk",
        "table",
        "dining table",
        "bed",
        "tv",
        "monitor",
        "backpack",
        "suitcase",
    }
)


# Maps descriptive CLIP detection prompts back to canonical labels so synonymous
# prompts boost recall without cluttering screen labels or voice answers.
DETECTION_LABEL_ALIASES: dict[str, str] = {
    "ballpoint pen": "pen",
    "ink pen": "pen",
    "fountain pen": "pen",
    "writing pen": "pen",
    "gel pen": "pen",
    "plastic pen": "pen",
    "mechanical pencil": "pencil",
    "wristwatch": "watch",
    "smartwatch": "watch",
    "analog watch": "watch",
    "digital watch": "watch",
    "eyeglasses": "glasses",
    "sunglasses": "glasses",
    "smartphone": "cell phone",
    "water bottle": "bottle",
    "coffee mug": "mug",
    "earphones": "earbuds",
    "airpods": "earbuds",
    "remote control": "remote",
    "key": "keys",
    "house key": "keys",
    "car key": "keys",
    "metal key": "keys",
    "set of keys": "keys",
    "keychain": "keys",
    "tote bag": "handbag",
    "sofa": "couch",
    "table": "dining table",
    "soda can": "can",
    "alarm clock": "clock",
}

# Groups of visually similar items where only the highest-scoring box at the same
# location should be kept (prevents one pen showing stacked pen + marker + pencil boxes).
OVERLAP_CONFLICT_GROUPS: Tuple[frozenset[str], ...] = (
    frozenset({"pen", "pencil", "marker", "highlighter"}),
)

# 3-tier confidence thresholds:
# - Small/thin handheld items (pen, keys, watch, etc.) use the base floor (0.14)
# - Normal everyday objects (bottle, cup, mug, etc.) require >= 0.22
# - Furniture & high false-positive webcam classes (cell phone, glasses, remote, etc.)
#   require >= 0.34 so blurry indoor objects/hands don't hallucinate as gray/white phones.
SMALL_HANDHELD_CLASSES: frozenset[str] = frozenset(
    {
        "pen",
        "pencil",
        "marker",
        "highlighter",
        "watch",
        "keys",
        "coin",
        "earbuds",
        "usb drive",
        "spoon",
        "eraser",
        "scissors",
        "stapler",
        "charger",
        "flashlight",
        "apple",
        "orange",
    }
)
NORMAL_OBJECT_MIN_SCORE: float = 0.18
HIGH_CONFIDENCE_CLASSES: frozenset[str] = NON_HOLDABLE_CLASSES | frozenset(
    {"laptop", "keyboard", "glasses", "card", "wallet", "book"}
)
HIGH_CONFIDENCE_MIN_SCORE: float = 0.30
# Classes where open-vocabulary YOLO-World tends to hallucinate on hands or random rectangular indoor items.
STRICT_WORLD_CLASSES: frozenset[str] = frozenset({"cell phone", "remote"})
STRICT_WORLD_MIN_SCORE: float = 0.45
# Flat rectangular objects cannot physically appear as super-skinny stick/pen shapes (>= 2.8:1).
ASPECT_CAPPED_FLAT_CLASSES: frozenset[str] = frozenset(
    {"cell phone", "remote", "wallet", "card", "tablet"}
)
FLAT_CLASS_MAX_ASPECT_RATIO: float = 2.8
# Trained classes that still benefit from keeping YOLO-World active alongside custom weights
# as a dual detector ensemble (merged cleanly via cross-model NMS).
DUAL_WORLD_ENSEMBLE_CLASSES: frozenset[str] = frozenset({"pen", "pencil", "marker", "keys"})


# Friendly spoken-word aliases normalized to our active vocabulary labels.
CLASS_ALIASES: dict[str, str] = {
    "phone": "cell phone",
    "smartphone": "cell phone",
    "mobile": "cell phone",
    "mobile phone": "cell phone",
    "iphone": "cell phone",
    "android": "cell phone",
    "water bottle": "bottle",
    "mouse": "computer mouse",
    "specs": "glasses",
    "eyeglasses": "glasses",
    "sunglasses": "glasses",
    "spectacles": "glasses",
    "earphones": "earbuds",
    "airpods": "earbuds",
    "headset": "headphones",
    "coffee mug": "mug",
    "coffee cup": "cup",
    "teacup": "cup",
    "id card": "card",
    "ballpoint": "pen",
    "ballpoint pen": "pen",
    "gel pen": "pen",
    "ink pen": "pen",
    "fountain pen": "pen",
    "writing pen": "pen",
    "mechanical pencil": "pencil",
    "colored pencil": "pencil",
    "coloured pencil": "pencil",
    "lead pencil": "pencil",
    "sharpie": "marker",
    "marker pen": "marker",
    "highlighter pen": "marker",
    "sketch pen": "marker",
    "whiteboard marker": "marker",
    "permanent marker": "marker",
    "notepad": "notebook",
    "wristwatch": "watch",
    "smartwatch": "watch",
    "analog watch": "watch",
    "digital watch": "watch",
    "table": "dining table",
    "sofa": "couch",
    "television": "tv",
    "computer screen": "monitor",
    "laptop screen": "monitor",
    "key": "keys",
    "keychain": "keys",
    "remote control": "remote",
    "bag": "backpack",
    "wire": "cable",
    "cord": "cable",
}


CANONICAL_COLORS: Tuple[str, ...] = (
    "red",
    "orange",
    "yellow",
    "green",
    "blue",
    "purple",
    "pink",
    "brown",
    "black",
    "white",
    "gray",
)

# Spoken color aliases normalized to CANONICAL_COLORS.
COLOR_ALIASES: dict[str, str] = {
    "grey": "gray",
    "silver": "gray",
    "crimson": "red",
    "scarlet": "red",
    "maroon": "red",
    "navy": "blue",
    "cyan": "blue",
    "teal": "green",
    "lime": "green",
    "violet": "purple",
    "magenta": "pink",
    "gold": "yellow",
    "golden": "yellow",
    "tan": "brown",
    "beige": "brown",
}

# Classes that should not be prefixed with a dominant color tag on screen by default.
COLOR_SKIP_CLASSES: frozenset[str] = frozenset({"person"})


@dataclass
class AppConfig:
    """Central runtime configuration for camera, models, holding logic, and voice."""

    # Webcam / video input settings (1280x720 MJPG gives sharp detail on horizontal/thin pens)
    camera_index: int = 0
    video_path: Optional[Path] = None
    loop_video: bool = True
    frame_width: int = 1280
    frame_height: int = 720
    camera_fps: int = 30
    window_name: str = "Real-Time Voice-Controlled Object Detection"
    fullscreen: bool = False

    # Compute device & hybrid detection settings (auto-detects CUDA/ROCm/MPS/CPU cleanly)
    compute_device: str = "auto"
    detector_mode: str = "auto"  # "auto" | "hybrid" | "custom" | "yolo-world"
    custom_model_path: Optional[Path] = MODELS_DIR / "writing_tools_best.pt"
    custom_confidence_threshold: float = 0.12
    open_vocab_fallback_stride: int = 0  # 0 = auto (stride 2 GPU, stride 3 CPU)
    enable_small_hand_roi: bool = True

    # YOLO-World detector settings (used directly or as open-vocabulary fallback)
    yolo_model_name: str = "yolov8m-worldv2.pt"
    confidence_threshold: float = 0.11
    yolo_image_size: int = 800
    target_classes: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_TARGET_CLASSES)

    # Temporal stabilization settings (prevents flickering boxes & 1-frame spikes)
    stabilizer_iou_threshold: float = 0.20
    stabilizer_max_missed_frames: int = 7
    stabilizer_min_confirm_frames: int = 2
    stabilizer_immediate_confidence: float = 0.42
    stabilizer_bbox_alpha: float = 0.30
    holding_grace_frames: int = 2

    # MediaPipe Hands settings
    max_num_hands: int = 2
    min_hand_detection_confidence: float = 0.5
    min_hand_tracking_confidence: float = 0.5
    hand_min_certain_confidence: float = 0.65
    hand_inference_max_width: int = 640
    hand_use_video_mode: bool = True
    hand_landmarker_task_path: Path = MODELS_DIR / "hand_landmarker.task"
    hand_landmarker_model_url: str = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )

    # Spatial holding threshold & occlusion settings (resolution-independent)
    holding_norm_threshold: float = 0.35
    uncertain_norm_margin: float = 0.25
    holding_distance_threshold_px: float = 55.0
    uncertain_distance_margin_px: float = 20.0
    min_certain_object_confidence: float = 0.20
    edge_occlusion_margin_px: int = 8
    edge_occlusion_margin_ratio: float = 0.012
    max_holdable_frame_area_ratio: float = 0.45

    # Voice recognition & speech output settings (off by default when integrated with Sankalpa)
    voice_enabled_on_start: bool = False
    voice_mic_device_index: Optional[int] = None
    voice_listen_timeout_s: float = 1.0
    voice_phrase_time_limit_s: float = 6.0
    voice_ambient_adjust_s: float = 0.4
    voice_pause_threshold_s: float = 0.72
    voice_echo_guard_s: float = 0.28
    voice_energy_min: float = 75.0
    voice_energy_max: float = 260.0
    voice_language: str = "en-US"
    speech_rate: int = 200
    speech_volume: float = 1.0
    repeat_speech_cooldown_s: float = 3.0
    enable_gemini_fallback: bool = False  # Optional; basic answers never depend on Gemini
    gemini_model: str = "gemini-2.5-flash"

    # Local IPC bridge settings (allows Sankalpa / external tools to query live webcam state)
    enable_vision_bridge: bool = True
    vision_bridge_host: str = "127.0.0.1"
    vision_bridge_port: int = field(default_factory=default_vision_bridge_port)

    # Color classification & focus filtering settings
    enable_color_detection: bool = True
    color_crop_margin_ratio: float = 0.16

    # Display colors (BGR for OpenCV)
    box_color_bgr: Tuple[int, int, int] = (0, 255, 0)
    focused_box_color_bgr: Tuple[int, int, int] = (0, 255, 120)
    held_box_color_bgr: Tuple[int, int, int] = (0, 220, 0)
    uncertain_box_color_bgr: Tuple[int, int, int] = (0, 200, 255)
    dimmed_box_color_bgr: Tuple[int, int, int] = (180, 180, 185)
    hand_landmark_color_bgr: Tuple[int, int, int] = (255, 210, 120)
    hand_connection_color_bgr: Tuple[int, int, int] = (245, 245, 245)
