# Sankalpa Object Detection (`object-detection/`)

A modular Python computer vision component integrated into **Sankalpa** (and also runnable standalone) that analyzes a live webcam feed or video file, detects **everyday objects** (`pen`, `pencil`, `marker`, `cell phone`, `watch`, `calculator`, `bottle`, `cup`, etc.) using **hybrid custom YOLO + YOLO-World**, detects hands using **MediaPipe Hands**, evaluates spatial hand–object proximity (`HELD` / `NOT_HELD` / `UNKNOWN`), tags dominant foreground object colors (CIELAB + HSV), and exposes a local loopback JSON TCP bridge (`127.0.0.1:47614` or `SANKALPA_VISION_PORT`) so **Sankalpa** handles all voice commands and spoken female TTS answers.

---

## Project Architecture

```text
sankalpa/object-detection/
├── main.py                  # CLI entry point (--bridge-port, --video, --upload, etc.)
├── config.py                # Central configuration, model paths, thresholds & vocabulary
├── requirements.txt         # Python dependencies
├── README.md                # Component setup and usage documentation
├── .gitignore
├── models/                  # Local model weights directory (created automatically; excluded from Git)
├── tests/                   # Automated pytest unit test suite
├── training/                # Optional dataset prep, webcam capture & portable YOLO trainer
│   ├── boost_pen_pencil.py  # Close-up & rotated horizontal pen/pencil crop generator
│   ├── collect_webcam.py    # Interactive webcam collector & mouse box labeler
│   ├── prepare_datasets.py  # Verified LVIS v1.0 + Open Images V7 + webcam dataset builder
│   └── train_custom.py      # Hardware-portable CUDA / ROCm / MPS / CPU fine-tuning script
└── src/
    ├── __init__.py
    ├── application.py       # OpenCV HUD loop, keyboard/video controls, & bridge lifecycle
    ├── camera.py            # Webcam stream + local video file / picker (--video / --upload)
    ├── color_detector.py    # Lab + HSV foreground-novelty color classification
    ├── detector.py          # Hybrid custom YOLO + YOLO-World open-vocabulary detector & stabilizer
    ├── device_utils.py      # Portable GPU/MPS/ROCm/CPU auto-detection & VRAM defaults
    ├── hand_detector.py     # MediaPipe Hands wrapper (VIDEO mode / solutions fallback)
    ├── holding_logic.py     # Resolution-independent HELD / NOT_HELD / UNKNOWN holding logic
    ├── speech_output.py     # Dedicated-thread pyttsx3 TTS engine (for standalone voice mode)
    ├── vision_bridge.py     # Loopback TCP JSON server (ping, status, ask, focus, clear_focus, quit)
    └── voice_assistant.py   # Thread-safe NLU query processor & grounded answers
```

### Data Flow
1. `WebcamStream` (`src/camera.py`) reads live BGR frames with `BUFFERSIZE = 1` without blocking.
2. `ObjectDetector` (`src/detector.py`) auto-selects the best compute device (`src/device_utils.py`) and runs in **hybrid** mode when `models/writing_tools_best.pt` (3-class specialist: `pen`, `pencil`, `marker`) or `models/everyday_custom_best.pt` is present — combining fine-tuned writing-tool accuracy with `YOLO-World` (`yolov8m-worldv2.pt`) open-vocabulary fallback for all remaining everyday classes and spoken voice additions.
3. `annotate_detection_colors()` (`src/color_detector.py`) combines **CIELAB background novelty weighting** and **HSV + Lab perceptual chroma gating** to estimate true foreground color on thin/diagonal pens without confusing dim black plastics or specular glare.
4. `HandDetector` (`src/hand_detector.py`) downscales frames up to `hand_inference_max_width` (`640` px), runs MediaPipe Hands (`RunningMode.VIDEO` with monotonic timestamps when supported), and projects 21 landmarks back to original frame pixels.
5. `assess_scene()` (`src/holding_logic.py`) computes hand-size-normalized landmark distances, grip geometry, and partial-occlusion guards to produce explicit **`HELD`**, **`NOT_HELD`**, or **`UNKNOWN`** outcomes.
6. `ObjectDetectionApp` (`src/application.py`) updates `SharedDetectionState` asynchronously and renders the OpenCV HUD using single-copy ROI blending (`render_hud`).
7. `VoiceAssistant` (`src/voice_assistant.py`) understands the questions Sankalpa passes on and answers them from the latest scene. It does not listen itself.

---

## Installation (Windows & Linux, Multi-Hardware)

**Recommended Python:** Python **3.11** (official prebuilt `mediapipe` wheels work out of the box). Python 3.13+ is also supported with `audioop-lts` / `standard-aifc` in `requirements.txt` and MediaPipe's `HandLandmarker` fallback.

```powershell
# 1. Navigate into Sankalpa's object-detection folder
cd "object-detection"

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS bash/zsh:
# source .venv/bin/activate

# 3. Install portable base dependencies (CPU-ready & Apple Silicon MPS-ready)
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Model Weights (`object-detection/models/`, Excluded from Git)

The `object-detection/models/` folder is created automatically at runtime when missing. Large model weights are **never committed to Git**:

| Weight file | Purpose | How obtained |
|---|---|---|
| `models/yolov8m-worldv2.pt` | Open-vocabulary `YOLO-World` detector (required fallback / default) | Placed manually in `object-detection/models/`, or downloaded automatically on first run |
| `models/writing_tools_best.pt` | Optional custom YOLO weights for `pen`, `pencil`, `marker` (hybrid mode) | Placed manually in `object-detection/models/` or trained with `training/train_custom.py`; if missing, `--detector-mode auto` falls back cleanly to `yolo-world` |
| `models/open_images_best.pt` | Optional 15-class custom weights (`--custom-model models/open_images_best.pt`) | Trained separately and placed in `object-detection/models/` |
| `models/hand_landmarker.task` | MediaPipe Tasks hand model (used on Python 3.12+/3.13) | Placed manually in `object-detection/models/`, or downloaded automatically on first run |
| `weights/clip/ViT-B-32.pt` | CLIP ViT-B/32 text encoder (~338 MB, used by `YOLO-World`) | Placed manually in `object-detection/weights/clip/`, or downloaded automatically by Ultralytics on first run |

## Vision Bridge & Launching with Sankalpa

Sankalpa discovers this folder automatically at `sankalpa/object-detection/` (or via `SANKALPA_VISION_DIR`) and runs its `main.py --bridge-port <port>` with `object-detection/.venv`'s Python.

- **Default TCP bind:** `127.0.0.1:47614` (override via `SANKALPA_VISION_PORT` env var or `--bridge-port PORT`).
- **Supported bridge commands (line-delimited JSON):** `ping`, `state` / `status`, `ask`, `focus`, `clear_focus`, `quit`.
- **Voice integration:** `object-detection` starts muted (`voice_enabled_on_start = False`); Sankalpa owns wake-word listening and speaks answers aloud.
- **Complete Sankalpa run (from repo root):**
  - Windows: `windows\start-sankalpa.cmd`
  - Linux / CLI: `sankalpa listen` or `sankalpa vision --start`, then `sankalpa vision "Am I holding a pen?"`.

### Optional Hardware Acceleration Setup
`requirements.txt` stays hardware-neutral so CPU-only and macOS installs never pull unwanted driver dependencies. To enable GPU acceleration for faster training and inference:

- **NVIDIA GPU (Windows / Linux — CUDA):**
  Install official PyTorch CUDA wheels matching your driver from [pytorch.org](https://pytorch.org/get-started/locally/), for example CUDA 12.6:
  ```powershell
  pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/cu126 torch torchvision
  ```
- **AMD GPU (Linux — ROCm):**
  Install PyTorch ROCm wheels (`rocm6.x`) from PyTorch's official selector (`pip install --force-reinstall --no-deps --index-url https://download.pytorch.org/whl/rocm6.2 torch torchvision`). *(On Windows without ROCm, the app automatically falls back to CPU safely.)*
- **Apple Silicon (macOS — MPS):**
  Standard macOS PyTorch wheels installed by `pip install -r requirements.txt` include `mps` support automatically.
- **CPU-only Systems:**
  No extra packages needed; `--device auto` automatically selects `"cpu"` and conservative fallback settings.

> **Note on PyAudio (Windows/Linux):** `pip install PyAudio` installs prebuilt wheels on Windows. On Ubuntu/Debian Linux you may need `sudo apt-get install portaudio19-dev python3-pyaudio` first, or pass `--no-voice`.
> **First launch internet requirement:** On the first run, Ultralytics downloads model weights and CLIP text encoder assets (and MediaPipe downloads `hand_landmarker.task` when using the Tasks API). Subsequent runs use cached files.

---

## How to Run

```powershell
# Standard launch (auto-detects GPU/MPS/CPU and uses hybrid mode if custom model exists)
python main.py

# Optional flags:
python main.py --device auto --detector-mode auto --imgsz 640 --conf 0.14 --custom-conf 0.15
python main.py --detector-mode yolo-world   # Force pretrained open-vocabulary YOLO-World only
python main.py --detector-mode custom       # Run only the fine-tuned custom model
python main.py --device cpu                 # Force CPU inference
python main.py --camera 0 --width 1280 --height 720
python main.py --video path\to\video.mp4     # Analyze a local video file
python main.py --upload                    # Open a file picker dialog to select a video
python main.py --bridge-port 47614         # Configure loopback TCP port (default 47614 / SANKALPA_VISION_PORT)
python main.py --no-bridge                 # Disable loopback TCP bridge for standalone-only run
python main.py --hand-conf 0.55 --hold-norm 0.35 --mic-index 0
python main.py --fullscreen                # Launch directly in full-screen display mode
python main.py --no-color                  # Disable HSV color prefixing
python main.py --no-small-roi              # Disable automatic zoomed hand-ROI pass
python main.py --classes pen cup bottle    # Restrict detection to specific classes
```

## Custom Dataset Collection & Portable Fine-Tuning

```powershell
# 1. Capture & label real webcam images of YOUR pens, pencils & markers ([T] countdown timer, [R] reuse box, [B] background)
python training/collect_webcam.py --preset writing_tools

# 2. Prepare unified 3-class writing-tools dataset (LVIS + OpenImages + datasets/external + datasets/webcam_custom)
python training/prepare_datasets.py --preset writing_tools --cleanup-cache

# 3. (Recommended) Add multi-scale zoomed, horizontal, diagonal & occluded crops
python training/boost_pen_pencil.py --dataset-dir datasets/writing_tools

# 4. Fine-tune portable 3-class YOLO detector (CUDA / ROCm / MPS / CPU auto-detected, erasing=0.0 for thin pens)
python training/train_custom.py --preset writing_tools --epochs 20
# Optional overrides for low-RAM/CPU or custom GPUs:
# python training/train_custom.py --preset writing_tools --device cpu --batch 4 --imgsz 416 --workers 2 --no-amp
```

## Configuration Options

All runtime settings live in `AppConfig` (`config.py`), with key settings exposed in `main.py`:

| Setting / CLI Flag | Default | Purpose |
|---|---|---|
| `compute_device` / `--device` | `"auto"` | Auto-selects `cuda:0` (CUDA/ROCm), `mps`, `xpu`, or `cpu` |
| `detector_mode` / `--detector-mode` | `"auto"` | `"auto"` (`hybrid` if custom weights exist), `"hybrid"`, `"custom"`, or `"yolo-world"` |
| `custom_model_path` / `--custom-model` | `"models/writing_tools_best.pt"` | Fine-tuned custom YOLO checkpoint path (`writing_tools_best.pt` or optional `open_images_best.pt`) |
| `custom_confidence_threshold` / `--custom-conf` | `0.12` | Base custom model floor (`0.12` small pen/pencil/marker, `0.32` larger trained objects) |
| `yolo_model_name` / `--model` | `"yolov8m-worldv2.pt"` | Open-vocabulary YOLO-World weights path |
| `yolo_image_size` / `--imgsz` | `800` | YOLO inference image size (`800` on GPU for small objects, auto-capped cleanly on CPU) |
| `confidence_threshold` / `--conf` | `0.11` | Base YOLO-World confidence (`0.11` small items, `0.18` normal, `0.32` scene, `0.45` strict phones) |
| `frame_width`, `frame_height` / `--width`, `--height` | `1280`, `720` | Requested webcam capture resolution |
| `fullscreen` / `--fullscreen` | `False` | Start in full-screen display (`F` toggles anytime; resizable window by default) |
| `min_hand_detection_confidence` / `--hand-conf` | `0.5` | Minimum MediaPipe hand confidence |
| `holding_norm_threshold` / `--hold-norm` | `0.35` | Hand-size-normalized grip distance limit |
| `holding_distance_threshold_px` / `--hold-threshold` | `55.0` | Holding sensitivity scale around baseline `55.0` |
| `voice_mic_device_index` / `--mic-index` | `None` | Optional microphone device index |
| `voice_enabled_on_start` | `False` | Vision-only default (`False`) so Sankalpa owns wake-word voice input and TTS |
| `vision_bridge_port` / `--bridge-port` | `47614` (`SANKALPA_VISION_PORT`) | Loopback TCP port for Sankalpa queries and focus commands |
| `enable_color_detection` / `--no-color` | `True` | Attach HSV object colors & color focus matching |

### Keyboard & HUD Controls (inside the OpenCV window)
| Control | Action |
|---|---|
| **`Q`** | Quit and release webcam/threads cleanly |
| **`S`** | Show and speak the current detection status |
| **`C`** / **`Esc`** / click **`[X] Remove Focus`** | Remove active color/object focus and show all objects normally |
| **`F`** | Toggle Fullscreen / Resizable Window |

---

## Testing Voice Commands

Once the window is open, say these to Sankalpa, after its wake word. Instruments and trays are never asked here: those
requests go to Sankalpa's tracker. The rows marked † are understood by this app but not sent to it by voice: Sankalpa
takes them as requests of its own (a spoken "quit" acts on the computer). Type them instead, for example
`sankalpa vision "What is the status?"`, and say *"stop object detection"* to close the window.

| Example Question | Grounded Response Behavior |
|---|---|
| *"Focus on the red pen"* / *"Only track blue"* | Highlights matching items brightly, dims all other objects in gray, and scopes follow-ups (*"Am I holding it?"*) |
| *"Show all"* / *"Clear focus"* / *"Remove focus"* | Removes the focus filter and restores normal display |
| *"What colors do you see?"* / *"What color is the pen?"* | Reports detected colors of visible or held items |
| *"Am I holding the blue pen?"* | Checks holding specifically on that color + object (multi-word targets supported, e.g., *"red cell phone"*) |
| *"What objects can you see?"* (also † *"What is on screen?"*) | Lists all detected objects with color and counts (e.g., *"I can see 1 red pen, 1 blue pen, and 1 person."*) |
| *"Am I holding a pen?"* | Answers *"Yes, you are holding a pen."* ONLY when a pen is spatially associated with an unobstructed hand; otherwise says *"I can see a pen, but it does not appear to be held."* or *"No, I cannot detect a pen."* |
| *"What am I holding?"* | Reports whichever holdable object(s) are currently in your hand. |
| *"Am I holding my phone?"* | Checks `cell phone` holding status (using spoken aliases in `config.py`). |
| *"Is there a pen?"* / *"Is there a cup?"* | Reports whether the requested object is visible. |
| *"Are there two pens?"* / *"How many pens can you see?"* | Checks exact object count or lists matching items in the latest frame. |
| *"Is there a red pen and a blue pen?"* | Checks compound multi-color queries individually without guessing. |
| *"Is my hand visible?"* | Reports how many hands MediaPipe currently sees. |
| † *"What is the status?"* | Summarizes objects, hand visibility, and held items. |
| † *"Help"* / *"Repeat"* / *"Recalibrate mic"* | Lists example voice questions, repeats the last answer, or recalibrates mic sensitivity |
| † *"Quit"* / *"Exit"* | Speaks goodbye and shuts down cleanly. |

> **Dynamic Open-Vocabulary Lookup:** If you ask about an item not yet in `DEFAULT_TARGET_CLASSES` (for example, *"Is there a stapler?"*), the assistant dynamically registers that class on the running YOLO-World detector so subsequent frames detect it.

---

## How Hand–Object Spatial Association Works

A visible object is **never** assumed to be held just because its bounding box is near a hand. Every detected object receives an explicit three-state holding verdict (`HELD`, `NOT_HELD`, or `UNKNOWN`):

1. **Non-holdable Scene Filtering:** Large scene classes (`person`, `chair`, `desk`, `dining table`, `couch`, `monitor`, etc.) or bounding boxes covering more than `45%` of the frame are classified as `SCENE_OBJECT` (`NOT_HELD`).
2. **Resolution-Independent Hand Scale:** `compute_hand_reference_size()` computes each hand's geometric span in pixels using the wrist-to-middle-MCP palm distance and hand bounding box, then normalizes all landmark-to-box distances by that hand span so thresholds behave consistently across `480p`, `720p`, and `1080p` streams as well as near vs. far hands.
3. **Grip Geometry (`HELD`):** An unobstructed object is marked **`HELD`** only when landmark geometry shows active engagement within `holding_norm_threshold` (default `0.35`): thumb-to-finger pinch (`#4` + another fingertip), two or more fingertips gripping near the box, or at least 2 landmarks inside the box with a fingertip close by.
4. **Insufficient Evidence or Occlusion (`UNKNOWN`):** If the object is near a hand without grip evidence (e.g., an open palm resting beside a pen on a table), if either the hand or object touches the resolution-scaled frame border or has borderline confidence (`< 0.20` for objects or `< 0.65` for hands), or if hand tracking is unavailable, the verdict is **`UNKNOWN`** and voice Q&A never reports `"Yes"`.
5. **Separated / No Hand (`NOT_HELD`):** When no hand is visible or all hands are outside the uncertainty margin, the verdict is **`NOT_HELD`**.

---

## Automated Tests

Install `pytest` inside your `.venv` (if not already present) and run the offline test suite (no webcam or microphone needed). It also runs on GitHub on every push:

```powershell
pip install pytest
pytest -v
```

---

## Known Limitations

- **No microphone here:** Sankalpa listens and transcribes on the computer. This app's older listener sends microphone audio to Google (`recognize_google()`); it is never started, and refuses to start unless `SANKALPA_ALLOW_GOOGLE_SPEECH=1`. Do not set that where patients or staff can be heard.
- **2D monocular depth ambiguity:** Because a standard webcam has no depth sensor, placing a hand directly in front of or behind a pen resting on a table in 2D image space can still align fingertips with the box and appear held or `UNKNOWN`.
- **Dynamic lighting & HSV colors:** Strong warm/yellow indoor lighting or heavy glare on glossy plastics can shift HSV color classifications; dimming/focus thresholds assume typical neutral indoor lighting.
- **CPU speed with large class lists:** Running YOLO-World (`yolov8m-worldv2.pt`) on CPU at `640` px across `55` pruned classes runs at ~5–6 inference FPS while the camera display stays smooth, though lower-spec CPUs may benefit from `--classes pen cup bottle` or `--imgsz 448`.
- **MediaPipe Python version differences:** Python 3.11 uses `mp.solutions.hands` directly. On Python 3.13+, `mediapipe` uses the newer `HandLandmarker` Tasks API (`RunningMode.VIDEO` with automatic fallback to `IMAGE`, downloading `hand_landmarker.task` into `models/` on first launch).

---

## Troubleshooting

| Issue | Solution |
|---|---|
| **`Unable to access webcam at index 0`** | Close other apps using the camera (Zoom, Teams, Camera app), check Windows **Settings → Privacy & security → Camera**, or try `python main.py --camera 1`. |
| **`Mic unavailable` or `PyAudio` error** | Ensure your microphone is plugged in and permitted under Windows **Settings → Privacy & security → Microphone**. Reinstall `pip install PyAudio` or run `python main.py --no-voice`. |
| **`No module named 'audioop'` on Python 3.13** | Run `pip install audioop-lts standard-aifc` (already included in `requirements.txt` for Python ≥ 3.13). |
| **`Hand detection unavailable`** | Verify `mediapipe` installed cleanly (`python -c "import mediapipe"`). On Python 3.13, verify internet access on the first run so `hand_landmarker.task` can download into `models/`. |
| **YOLO-World fails to load** | Verify internet access on the first run so Ultralytics can download `yolov8m-worldv2.pt` and CLIP weights. |
| **No spoken audio on Windows** | Make sure Windows volume is up and `pywin32` is installed (`pip install pywin32`), which `pyttsx3` uses for SAPI5 speech synthesis. |
