"""Main application orchestrating webcam capture, async detection, HUD, and voice."""

from __future__ import annotations

import threading
import time
from typing import Any, List, Optional, Tuple

from config import AppConfig, ensure_runtime_dirs
from .camera import CameraError, WebcamStream
from .color_detector import annotate_detection_colors
from .detector import DetectionStabilizer, DetectorError, ObjectDetector, draw_detections
from .hand_detector import HandDetector, draw_hand_landmarks
from .holding_logic import HoldingHysteresis, SceneAssessment, assess_scene
from .speech_output import SpeechOutput
from .vision_bridge import VisionBridgeServer
from .voice_assistant import ParsedIntent, SharedDetectionState, VoiceAssistant, answer_intent

try:
    import numpy as np
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    np = None  # type: ignore[assignment]
    _NUMPY_IMPORT_ERROR: Optional[Exception] = exc
else:
    _NUMPY_IMPORT_ERROR = None

try:
    import cv2
except ImportError as exc:  # pragma: no cover - surfaced cleanly at runtime
    cv2 = None  # type: ignore[assignment]
    _CV2_IMPORT_ERROR: Optional[Exception] = exc
else:
    _CV2_IMPORT_ERROR = None


def build_detection_status_line(assessment: SceneAssessment) -> str:
    """Create a concise HUD status banner summarizing visible, focused, and held objects."""
    parts: List[str] = []
    if assessment.focus_target.is_active:
        parts.append(f"FOCUS: {assessment.focus_target.describe().upper()}")
    elif assessment.pen_detected:
        parts.append("PEN DETECTED")

    total_objects = len(assessment.detections)
    if total_objects == 0:
        parts.append("No objects detected")
    elif assessment.focus_target.is_active:
        focused = assessment.focused_counts
        dimmed_n = len(assessment.dimmed_results)
        if focused:
            summary = ", ".join(
                f"{cnt} {name}" for name, cnt in sorted(focused.items(), key=lambda kv: (-kv[1], kv[0]))[:3]
            )
            parts.append(f"Matches: {summary}")
        else:
            parts.append("Matches: 0")
        if dimmed_n:
            parts.append(f"{dimmed_n} dimmed")
    else:
        counts = assessment.colored_counts or assessment.object_counts
        summary = ", ".join(
            f"{cnt} {name}" for name, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        )
        if len(counts) > 4:
            summary += ", ..."
        parts.append(f"Objects ({total_objects}): {summary}")

    if assessment.held_objects:
        held_names = ", ".join(sorted({r.detection.display_name for r in assessment.held_objects}))
        parts.append(f"HELD: {held_names}")
    elif assessment.uncertain_objects:
        unc_names = ", ".join(sorted({r.detection.display_name for r in assessment.uncertain_objects}))
        parts.append(f"UNKNOWN: {unc_names}")

    return " | ".join(parts)


def clear_focus_button_rect(frame_width: int) -> Tuple[int, int, int, int]:
    """Return `(x1, y1, x2, y2)` for the HUD clickable 'Remove Focus' button."""
    x2 = max(180, frame_width - 14)
    x1 = max(16, x2 - 166)
    return (x1, 8, x2, 36)


_PANEL_OVERLAY_CACHE: Optional[Tuple[Tuple[int, ...], str, Any]] = None


def _get_dark_panel_template(panel_roi: Any) -> Any:
    """Reuse a single dark overlay buffer per `(shape, dtype)` instead of allocating every frame."""
    global _PANEL_OVERLAY_CACHE
    if np is None:
        dark = panel_roi.copy()
        dark[:] = (20, 20, 24)
        return dark
    key_shape = tuple(panel_roi.shape)
    key_dtype = str(panel_roi.dtype)
    cached = _PANEL_OVERLAY_CACHE
    if cached is not None and cached[0] == key_shape and cached[1] == key_dtype:
        return cached[2]
    dark = np.full(key_shape, (20, 20, 24), dtype=panel_roi.dtype)
    _PANEL_OVERLAY_CACHE = (key_shape, key_dtype, dark)
    return dark


def render_hud(
    frame: Any,
    assessment: Optional[SceneAssessment],
    ui_snapshot: dict,
    fps: float,
    config: AppConfig,
    controls_text: Optional[str] = None,
    paused: bool = False,
) -> Any:
    """Draw detections, hand landmarks, and the readable status HUD onto a frame."""
    if cv2 is None:
        return frame

    # Allocate one output buffer for HUD rendering instead of chaining full-frame copies.
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    panel_h = min(h, 76)
    if assessment is not None:
        annotated = draw_detections(
            frame=annotated,
            detections=assessment.detections,
            status_tags=assessment.status_tags,
            box_color=config.box_color_bgr,
            uncertain_color=config.uncertain_box_color_bgr,
            dimmed_color=config.dimmed_box_color_bgr,
            focused_color=config.focused_box_color_bgr,
            copy=False,
            top_margin=panel_h + 2,
        )
        if assessment.hands:
            annotated = draw_hand_landmarks(
                frame=annotated,
                hands=assessment.hands,
                landmark_color=config.hand_landmark_color_bgr,
                connection_color=config.hand_connection_color_bgr,
                copy=False,
            )
        status_line = build_detection_status_line(assessment)
        if not assessment.hand_detector_available:
            hand_line = "Hand: Unavailable (holding status cannot be determined)"
            hand_color = (0, 180, 255)
        elif assessment.hands:
            obscured_note = " (partially obscured)" if any(hand.partially_obscured for hand in assessment.hands) else ""
            hand_line = f"Hands: {len(assessment.hands)} visible{obscured_note}"
            hand_color = (0, 230, 180)
        else:
            hand_line = "Hands: None visible"
            hand_color = (180, 180, 180)
        if assessment.focus_target.is_active:
            banner_color = (0, 255, 140)
        else:
            banner_color = (0, 255, 0) if assessment.pen_detected else (235, 245, 255)
    else:
        status_line = "Starting object & hand detection..."
        hand_line = "Hands: Initializing..."
        hand_color = (200, 200, 200)
        banner_color = (235, 245, 255)

    # Compact dark header panel for detection status, hands, focus, and FPS (Q&A handled by Sankalpa).
    if panel_h > 0 and w > 0:
        panel_roi = annotated[0:panel_h, 0:w]
        dark_panel = _get_dark_panel_template(panel_roi)
        cv2.addWeighted(dark_panel, 0.72, panel_roi, 0.28, 0, dst=panel_roi)

    focus_label = ui_snapshot.get("focus_text") or "All"

    has_focus = bool(ui_snapshot.get("focus_text"))
    title_max_chars = max(44, (w - (210 if has_focus else 40)) // 8)
    max_chars = max(60, (w - 40) // 8)

    cv2.putText(
        annotated,
        status_line[:title_max_chars],
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        banner_color,
        1,
        cv2.LINE_AA,
    )
    if has_focus:
        bx1, by1, bx2, by2 = clear_focus_button_rect(w)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (45, 55, 195), -1)
        cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (120, 140, 255), 1)
        cv2.putText(
            annotated,
            "[X] Remove Focus",
            (bx1 + 14, by1 + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    paused_tag = "  |  PAUSED" if paused else ""
    line2 = f"{hand_line}  |  Focus: {focus_label}  |  FPS: {fps:.1f}{paused_tag}"
    cv2.putText(
        annotated,
        line2[: max_chars + 16],
        (16, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        hand_color,
        1,
        cv2.LINE_AA,
    )

    # Bottom controls legend bar
    cv2.rectangle(annotated, (0, h - 30), (w, h), (20, 20, 24), -1)
    cv2.putText(
        annotated,
        controls_text or "Controls: [Q] Quit   [S] Status   [C/Esc] Remove Focus   [F] Fullscreen",
        (16, h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    return annotated


class ObjectDetectionApp:
    """Coordinates webcam loop, async YOLO-World + MediaPipe inference, TTS, and Voice."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.shared_state = SharedDetectionState()
        self.camera = WebcamStream(
            camera_index=self.config.camera_index,
            width=self.config.frame_width,
            height=self.config.frame_height,
            fps=self.config.camera_fps,
            video_path=self.config.video_path,
            loop_video=self.config.loop_video,
        )
        self.detector = ObjectDetector(
            model_name=self.config.yolo_model_name,
            target_classes=self.config.target_classes,
            confidence_threshold=self.config.confidence_threshold,
            image_size=self.config.yolo_image_size,
            device=self.config.compute_device,
            custom_model_path=self.config.custom_model_path,
            custom_confidence_threshold=self.config.custom_confidence_threshold,
            detector_mode=self.config.detector_mode,
            open_vocab_fallback_stride=self.config.open_vocab_fallback_stride,
            enable_small_hand_roi=self.config.enable_small_hand_roi,
        )
        self.stabilizer = DetectionStabilizer(
            iou_threshold=self.config.stabilizer_iou_threshold,
            max_missed_frames=self.config.stabilizer_max_missed_frames,
            min_confirm_frames=self.config.stabilizer_min_confirm_frames,
            immediate_confidence=self.config.stabilizer_immediate_confidence,
            bbox_alpha=self.config.stabilizer_bbox_alpha,
        )
        self.hysteresis = HoldingHysteresis(
            grace_frames=self.config.holding_grace_frames,
            iou_threshold=self.config.stabilizer_iou_threshold,
        )
        self.hand_detector = HandDetector(
            max_num_hands=self.config.max_num_hands,
            min_detection_confidence=self.config.min_hand_detection_confidence,
            min_tracking_confidence=self.config.min_hand_tracking_confidence,
            edge_margin_px=self.config.edge_occlusion_margin_px,
            task_model_path=self.config.hand_landmarker_task_path,
            task_model_url=self.config.hand_landmarker_model_url,
            inference_max_width=self.config.hand_inference_max_width,
            min_certain_confidence=self.config.hand_min_certain_confidence,
            edge_margin_ratio=self.config.edge_occlusion_margin_ratio,
            use_video_mode=self.config.hand_use_video_mode,
        )
        self.speech_output = SpeechOutput(
            rate=self.config.speech_rate,
            volume=self.config.speech_volume,
            repeat_cooldown_s=self.config.repeat_speech_cooldown_s,
        )
        self.voice_assistant = VoiceAssistant(
            shared_state=self.shared_state,
            speech_output=self.speech_output,
            detector=self.detector,
            enabled=self.config.voice_enabled_on_start,
            listen_timeout_s=self.config.voice_listen_timeout_s,
            phrase_time_limit_s=self.config.voice_phrase_time_limit_s,
            ambient_adjust_s=self.config.voice_ambient_adjust_s,
            pause_threshold_s=self.config.voice_pause_threshold_s,
            echo_guard_s=self.config.voice_echo_guard_s,
            mic_device_index=self.config.voice_mic_device_index,
            enable_gemini_fallback=self.config.enable_gemini_fallback,
            gemini_model=self.config.gemini_model,
            energy_min=self.config.voice_energy_min,
            energy_max=self.config.voice_energy_max,
            language=self.config.voice_language,
        )

        # Async inference synchronization & display window mode
        self._frame_lock = threading.Lock()
        self._latest_frame: Optional[Any] = None
        self._new_frame_event = threading.Event()
        self._infer_stop_event = threading.Event()
        self._reset_tracking = threading.Event()
        self._infer_thread: Optional[threading.Thread] = None
        self._fullscreen: bool = self.config.fullscreen
        self._clear_focus_requested = threading.Event()
        self.vision_bridge: Optional[VisionBridgeServer] = (
            VisionBridgeServer(
                shared_state=self.shared_state,
                voice_assistant=self.voice_assistant,
                detector=self.detector,
                host=self.config.vision_bridge_host,
                port=self.config.vision_bridge_port,
            )
            if self.config.enable_vision_bridge
            else None
        )

    def _apply_window_mode(self) -> None:
        if cv2 is None:
            return
        mode = cv2.WINDOW_FULLSCREEN if self._fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty(self.config.window_name, cv2.WND_PROP_FULLSCREEN, mode)
        if not self._fullscreen:
            scale = min(
                1.0,
                1280.0 / max(1, self.camera.actual_width),
                720.0 / max(1, self.camera.actual_height),
            )
            win_w = max(320, int(round(self.camera.actual_width * scale)))
            win_h = max(240, int(round(self.camera.actual_height * scale)))
            cv2.resizeWindow(self.config.window_name, win_w, win_h)

    def _clear_focus_action(self, source_label: str) -> None:
        self.shared_state.clear_focus()
        clear_text = "Focus cleared. Showing all objects normally."
        self.shared_state.record_exchange(source_label, clear_text)
        print(f"[INFO] {clear_text}")

    def _on_mouse(self, event: int, x: int, y: int, _flags: int, _userdata: Any) -> None:
        if cv2 is None or event != cv2.EVENT_LBUTTONDOWN:
            return
        if not self.shared_state.get_focus().is_active:
            return
        bx1, by1, bx2, by2 = clear_focus_button_rect(self.camera.actual_width)
        if bx1 <= x <= bx2 and by1 <= y <= by2:
            self._clear_focus_requested.set()

    def _submit_frame(self, frame: Any) -> None:
        with self._frame_lock:
            self._latest_frame = frame
        self._new_frame_event.set()

    def _inference_loop(self) -> None:
        """Continuously process the newest webcam frame on a background thread."""
        while not self._infer_stop_event.is_set():
            if not self._new_frame_event.wait(timeout=0.1):
                continue
            self._new_frame_event.clear()

            with self._frame_lock:
                frame = self._latest_frame
                self._latest_frame = None

            if frame is None:
                continue

            if self._reset_tracking.is_set():
                self._reset_tracking.clear()
                self.stabilizer.reset()
                self.hysteresis.reset()

            hands, hand_ok = self.hand_detector.detect(frame)
            try:
                raw_detections = self.detector.detect(
                    frame,
                    hand_boxes=[h.bbox for h in hands] if hands else None,
                )
            except DetectorError as exc:
                print(f"[ERROR] Detection failed: {exc}")
                raw_detections = []

            colored_detections = annotate_detection_colors(
                frame=frame,
                detections=raw_detections,
                enabled=self.config.enable_color_detection,
                crop_margin_ratio=self.config.color_crop_margin_ratio,
            )
            detections = self.stabilizer.update(colored_detections)
            active_focus = self.shared_state.get_focus()

            assessment = assess_scene(
                detections=detections,
                hands=hands,
                frame_shape=frame.shape[:2],
                hand_detector_available=hand_ok,
                hand_detector_error=self.hand_detector.error_message,
                holding_threshold_px=self.config.holding_distance_threshold_px,
                uncertain_margin_px=self.config.uncertain_distance_margin_px,
                min_certain_confidence=self.config.min_certain_object_confidence,
                edge_margin_px=self.config.edge_occlusion_margin_px,
                max_frame_area_ratio=self.config.max_holdable_frame_area_ratio,
                focus_target=active_focus,
                holding_norm_threshold=self.config.holding_norm_threshold,
                uncertain_norm_margin=self.config.uncertain_norm_margin,
                edge_margin_ratio=self.config.edge_occlusion_margin_ratio,
            )
            assessment = self.hysteresis.stabilize(assessment)
            self.shared_state.update_assessment(assessment)

    def run(self) -> int:
        """Initialize subsystems and execute the real-time webcam detection loop."""
        if np is None:
            print(f"[ERROR] NumPy is not installed: {_NUMPY_IMPORT_ERROR}")
            print("Install dependencies with: pip install -r requirements.txt")
            return 1
        if cv2 is None:
            print(f"[ERROR] OpenCV is not installed: {_CV2_IMPORT_ERROR}")
            print("Install dependencies with: pip install -r requirements.txt")
            return 1

        ensure_runtime_dirs()
        print("[INFO] Loading object detector model(s) (this only happens once)...")
        try:
            self.detector.load()
            print(
                f"[INFO] Detector ready (mode={self.detector.active_mode}, "
                f"device={self.detector.active_device})."
            )
        except DetectorError as exc:
            print(f"[ERROR] {exc}")
            return 1

        print("[INFO] Initializing MediaPipe Hands...")
        if not self.hand_detector.load():
            print(f"[WARNING] {self.hand_detector.error_message}")
            print("[WARNING] Continuing in object-detection-only mode; holding status will be marked unavailable.")

        if self.camera.is_video_file:
            print(f"[INFO] Opening video file: {self.camera.video_path}...")
        else:
            print("[INFO] Opening webcam...")
        try:
            self.camera.open()
            if self.camera.is_video_file:
                print(
                    f"[INFO] Video ready at {self.camera.actual_width}x{self.camera.actual_height} "
                    f"@ {self.camera.source_fps:.1f} fps."
                )
            else:
                print(f"[INFO] Webcam ready at {self.camera.actual_width}x{self.camera.actual_height}.")
        except CameraError as exc:
            print(f"[ERROR] {exc}")
            self.hand_detector.close()
            return 1

        self._infer_stop_event.clear()
        self._infer_thread = threading.Thread(
            target=self._inference_loop,
            name="inference-worker",
            daemon=True,
        )
        self._infer_thread.start()

        # Voice listening and spoken answers belong exclusively to Sankalpa.
        self.shared_state.set_voice_status("Sankalpa")
        if self.camera.is_video_file:
            print(
                "[INFO] Running video analysis! Press Space to pause/resume, R to replay, "
                "Q to quit, S for status, C/Esc to remove focus, F for fullscreen."
            )
        else:
            print(
                "[INFO] Running! Voice input & spoken answers are handled by Sankalpa. "
                "Press Q to quit, S for status, C/Esc to remove focus, F for fullscreen."
            )

        if self.vision_bridge is not None:
            self.vision_bridge.set_camera_ready(True)
            if self.vision_bridge.start():
                print(
                    f"[INFO] Vision bridge listening on "
                    f"{self.config.vision_bridge_host}:{self.vision_bridge.bound_port}."
                )
            else:
                print(f"[WARNING] {self.vision_bridge.error_message}")

        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        self._apply_window_mode()
        cv2.setMouseCallback(self.config.window_name, self._on_mouse)
        prev_t = time.monotonic()
        fps = 0.0
        is_video = self.camera.is_video_file
        frame_interval = 1.0 / max(1.0, self.camera.source_fps)
        next_frame_t = prev_t
        paused = False
        eof_logged = False
        last_frame: Optional[Any] = None
        controls_text = (
            "Controls: [Space] Pause   [R] Replay   [Q] Quit   [S] Status   [C/Esc] Remove Focus   [F] Fullscreen"
            if is_video
            else None
        )

        try:
            while not self.shared_state.should_exit():
                if is_video:
                    now = time.monotonic()
                    if not paused and now >= next_frame_t:
                        next_frame_t += frame_interval
                        if now - next_frame_t > 0.25:
                            next_frame_t = now + frame_interval
                        ok, frame = self.camera.read_frame()
                        if ok and frame is not None:
                            if self.camera.looped_this_read:
                                self._reset_tracking.set()
                            dt = max(1e-6, now - prev_t)
                            prev_t = now
                            fps = (0.85 * fps + 0.15 * (1.0 / dt)) if fps > 0 else (1.0 / dt)
                            last_frame = frame
                            eof_logged = False
                            self._submit_frame(frame)
                        elif self.camera.ended:
                            paused = True
                            if not eof_logged:
                                print("[INFO] End of video reached. Press [R] to replay or [Q] to quit.")
                                eof_logged = True
                    if last_frame is None:
                        if cv2.waitKey(10) & 0xFF in (ord("q"), ord("Q")):
                            break
                        continue
                    active_frame = last_frame
                else:
                    ok, frame = self.camera.read_frame()
                    if not ok or frame is None:
                        print("[WARNING] Failed to grab webcam frame; retrying...")
                        time.sleep(0.03)
                        if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                            break
                        continue

                    now = time.monotonic()
                    dt = max(1e-6, now - prev_t)
                    prev_t = now
                    fps = (0.85 * fps + 0.15 * (1.0 / dt)) if fps > 0 else (1.0 / dt)

                    # Pass the latest unmutated camera frame reference without redundant copies.
                    self._submit_frame(frame)
                    active_frame = frame

                assessment, _ = self.shared_state.get_assessment()
                ui_snap = self.shared_state.snapshot_ui()
                display_frame = render_hud(
                    frame=active_frame,
                    assessment=assessment,
                    ui_snapshot=ui_snap,
                    fps=fps,
                    config=self.config,
                    controls_text=controls_text,
                    paused=paused,
                )
                cv2.imshow(self.config.window_name, display_frame)

                if self._clear_focus_requested.is_set():
                    self._clear_focus_requested.clear()
                    self._clear_focus_action("Remove focus (Click)")

                wait_ms = 25 if (is_video and paused) else (5 if is_video else 15)
                key = cv2.waitKey(wait_ms) & 0xFF
                if key in (ord("q"), ord("Q")):
                    break
                if is_video and key == 32:
                    if self.camera.ended:
                        self.camera.restart()
                        self._reset_tracking.set()
                        paused = False
                        eof_logged = False
                        next_frame_t = time.monotonic()
                    else:
                        paused = not paused
                        if not paused:
                            prev_t = time.monotonic()
                            next_frame_t = prev_t
                elif is_video and key in (ord("r"), ord("R")):
                    self.camera.restart()
                    self._reset_tracking.set()
                    paused = False
                    eof_logged = False
                    prev_t = time.monotonic()
                    next_frame_t = prev_t
                elif key in (ord("s"), ord("S")):
                    status_text = answer_intent(ParsedIntent(kind="status"), assessment, detector=self.detector)
                    self.shared_state.record_exchange("Status check (S)", status_text)
                    print(f"[STATUS] {status_text}")
                elif key in (ord("c"), ord("C")):
                    self._clear_focus_action("Remove focus (C)")
                elif key == 27 and self.shared_state.get_focus().is_active:
                    self._clear_focus_action("Remove focus (Esc)")
                elif key in (ord("f"), ord("F")):
                    self._fullscreen = not self._fullscreen
                    self._apply_window_mode()
                    print(f"[INFO] Display mode: {'Fullscreen' if self._fullscreen else 'Windowed'}.")

                # Stop gracefully if the user closed the window using the title-bar X button.
                if cv2.getWindowProperty(self.config.window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")
        finally:
            self.shutdown()

        return 0

    def shutdown(self) -> None:
        """Release all hardware, thread, and GUI resources cleanly."""
        if self.vision_bridge is not None:
            self.vision_bridge.stop()

        self._infer_stop_event.set()
        self._new_frame_event.set()
        if self._infer_thread is not None and self._infer_thread.is_alive():
            self._infer_thread.join(timeout=5.0)
        self._infer_thread = None

        self.voice_assistant.stop()
        self.speech_output.stop()
        self.hand_detector.close()
        self.camera.release()
        if cv2 is not None:
            try:
                cv2.destroyAllWindows()
            except Exception:
                pass
