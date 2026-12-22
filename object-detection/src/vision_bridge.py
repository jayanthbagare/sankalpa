"""Local loopback IPC bridge exposing live webcam detections and query handling.

Designed to let Sankalpa (and other local tools) query live webcam object/hand
state, run grounded questions ("Am I holding a black pen?"), and adjust focus filters
without opening a second webcam or fighting over the microphone.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from typing import Any, Dict, List, Optional

from .detector import ObjectDetector
from .holding_logic import FocusTarget, SceneAssessment
from .voice_assistant import ParsedIntent, SharedDetectionState, VoiceAssistant, answer_intent


def _serialize_result(result: Any) -> Dict[str, Any]:
    det = result.detection
    return {
        "label": det.label,
        "color": det.color,
        "display_name": det.display_name,
        "confidence": round(float(det.confidence), 3),
        "bbox": [int(v) for v in det.bbox],
        "status": result.status,
        "holding_state": result.holding_state,
        "focus_matched": bool(result.focus_matched),
        "partially_obscured": bool(result.partially_obscured),
    }


def build_scene_summary(assessment: Optional[SceneAssessment]) -> str:
    """Create a concise 1-2 sentence plain-English snapshot of current webcam detections."""
    if assessment is None:
        return "Webcam detection is warming up."

    parts: List[str] = []
    counts = assessment.colored_counts or assessment.object_counts
    if counts:
        top = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:6]
        listing = ", ".join(f"{cnt} {name}" for name, cnt in top)
        parts.append(f"Webcam sees {listing}")
    else:
        parts.append("Webcam sees no detected objects")

    if assessment.held_objects:
        held = ", ".join(r.detection.display_name for r in assessment.held_objects)
        parts.append(f"held in hand: {held}")
    elif assessment.uncertain_objects:
        unc = ", ".join(r.detection.display_name for r in assessment.uncertain_objects)
        parts.append(f"possibly held (uncertain): {unc}")

    if assessment.focus_target.is_active:
        parts.append(f"focus={assessment.focus_target.describe()}")

    if not assessment.hand_detector_available:
        parts.append("hand detector unavailable")
    else:
        parts.append(f"hands visible={len(assessment.hands)}")

    return "; ".join(parts) + "."


def serialize_scene_state(
    shared_state: SharedDetectionState,
    detector: Optional[ObjectDetector] = None,
    camera_ready: bool = True,
) -> Dict[str, Any]:
    """Serialize the latest `SharedDetectionState` into JSON-safe fields."""
    assessment, updated_at = shared_state.get_assessment()
    ui_snap = shared_state.snapshot_ui()
    focus = assessment.focus_target if assessment is not None else shared_state.get_focus()

    objects: List[Dict[str, Any]] = []
    held: List[Dict[str, Any]] = []
    uncertain: List[Dict[str, Any]] = []
    counts: Dict[str, int] = {}
    hands_visible = 0
    hand_available = False

    if assessment is not None:
        objects = [_serialize_result(r) for r in assessment.object_results]
        held = [_serialize_result(r) for r in assessment.held_objects]
        uncertain = [_serialize_result(r) for r in assessment.uncertain_objects]
        counts = dict(assessment.colored_counts or assessment.object_counts)
        hands_visible = len(assessment.hands)
        hand_available = bool(assessment.hand_detector_available)

    age_s = round(max(0.0, time.monotonic() - updated_at), 2) if updated_at > 0 else None
    return {
        "ok": True,
        "running": not shared_state.should_exit(),
        "camera_ready": bool(camera_ready and assessment is not None),
        "age_s": age_s,
        "voice_status": ui_snap.get("voice_status", ""),
        "last_question": ui_snap.get("last_question", ""),
        "last_answer": ui_snap.get("last_answer", ""),
        "hand_detector_available": hand_available,
        "hands_visible": hands_visible,
        "focus": {
            "active": focus.is_active,
            "color": focus.color or "",
            "label": focus.label or "",
            "description": focus.describe(),
        },
        "held": held,
        "uncertain": uncertain,
        "objects": objects,
        "counts": counts,
        "active_mode": detector.active_mode if detector is not None else "",
        "active_device": detector.active_device if detector is not None else "",
        "summary": build_scene_summary(assessment),
    }


MAX_REQUEST_CHARS = 64 * 1024


class VisionBridgeServer:
    """Line-delimited JSON TCP server on loopback for querying Object-Detection-AI."""

    def __init__(
        self,
        shared_state: SharedDetectionState,
        voice_assistant: Optional[VoiceAssistant] = None,
        detector: Optional[ObjectDetector] = None,
        host: str = "127.0.0.1",
        port: int = 47614,
    ) -> None:
        self.shared_state = shared_state
        self.voice_assistant = voice_assistant
        self.detector = detector
        self.host = host
        self.port = int(port)

        self.bound_port: Optional[int] = None
        self.available: bool = False
        self.error_message: str = ""
        self._camera_ready: bool = False

        self._server_socket: Optional[socket.socket] = None
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set_camera_ready(self, ready: bool) -> None:
        self._camera_ready = bool(ready)

    def start(self) -> bool:
        """Bind the loopback TCP port and start accepting requests on a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return self.available

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                # On Windows SO_REUSEADDR lets another program take the port over.
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.listen(8)
            sock.settimeout(0.5)
            self.bound_port = int(sock.getsockname()[1])
            self._server_socket = sock
        except OSError as exc:
            try:
                sock.close()
            except OSError:
                pass
            self.available = False
            self.error_message = f"Vision bridge could not bind {self.host}:{self.port} ({exc})"
            return False

        self._stop_event.clear()
        self.available = True
        self.error_message = ""
        self._thread = threading.Thread(target=self._serve_loop, name="vision-bridge", daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        """Shut down the loopback server cleanly."""
        self._stop_event.set()
        sock = self._server_socket
        self._server_socket = None
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        self.available = False

    def handle_request(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Process a single parsed JSON command dict and return a JSON-serializable response."""
        cmd = str(request.get("cmd", "")).strip().lower()
        if cmd == "ping":
            assessment, _ = self.shared_state.get_assessment()
            return {
                "ok": True,
                "running": not self.shared_state.should_exit(),
                "camera_ready": bool(self._camera_ready and assessment is not None),
            }

        if cmd in {"state", "status"}:
            return serialize_scene_state(
                self.shared_state,
                detector=self.detector,
                camera_ready=self._camera_ready,
            )

        if cmd == "ask":
            text = str(request.get("text", "")).strip()
            if not text:
                return {"ok": False, "error": "ask requires a non-empty 'text' field"}
            speak = bool(request.get("speak", False))
            force_speak = bool(request.get("force_speak", False))
            if self.voice_assistant is not None:
                intent, answer = self.voice_assistant.process_query(
                    text,
                    speak=speak,
                    force_speak=force_speak,
                    log_prefix="SANKALPA",
                )
            else:
                classes = self.detector.classes if self.detector is not None else ["pen"]
                from .voice_assistant import parse_intent

                intent = parse_intent(text, known_classes=classes)
                if intent.kind == "clear_focus":
                    self.shared_state.clear_focus()
                elif intent.kind == "set_focus":
                    flt = FocusTarget(color=intent.target_color, label=intent.target_object)
                    if flt.is_active:
                        self.shared_state.set_focus(flt)
                assessment, _ = self.shared_state.get_assessment()
                prev = self.shared_state.snapshot_ui().get("last_answer", "")
                answer = answer_intent(intent, assessment, detector=self.detector, last_answer=prev)
                self.shared_state.record_exchange(text, answer)
                if intent.kind == "exit":
                    self.shared_state.request_exit()
            return {
                "ok": True,
                "intent": intent.kind,
                "target_object": intent.target_object or "",
                "target_color": intent.target_color or "",
                "answer": answer,
                "exit_requested": self.shared_state.should_exit(),
            }

        if cmd == "focus":
            color = str(request.get("color", "")).strip().lower() or None
            label = str(request.get("label", "")).strip().lower() or None
            flt = FocusTarget(color=color, label=label)
            if not flt.is_active:
                return {"ok": False, "error": "focus requires 'color' or 'label'"}
            self.shared_state.set_focus(flt)
            assessment, _ = self.shared_state.get_assessment()
            answer = answer_intent(
                ParsedIntent(kind="set_focus", target_object=label, target_color=color, raw_text=flt.describe()),
                assessment,
                detector=self.detector,
            )
            self.shared_state.record_exchange(f"Focus: {flt.describe()}", answer)
            return {"ok": True, "focus": flt.describe(), "answer": answer}

        if cmd == "clear_focus":
            self.shared_state.clear_focus()
            text = "Focus cleared. Showing all objects normally."
            self.shared_state.record_exchange("Clear focus", text)
            return {"ok": True, "focus": "", "answer": text}

        if cmd == "quit":
            self.shared_state.request_exit()
            return {"ok": True, "stopping": True}

        return {"ok": False, "error": f"unknown command {cmd!r}"}

    def _serve_loop(self) -> None:
        while not self._stop_event.is_set() and self._server_socket is not None:
            try:
                conn, _ = self._server_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            with conn:
                try:
                    conn.settimeout(3.0)
                    reader = conn.makefile("r", encoding="utf-8", errors="replace")
                    raw_line = reader.readline(MAX_REQUEST_CHARS)
                    if not raw_line or not raw_line.strip():
                        resp: Dict[str, Any] = {"ok": False, "error": "empty request"}
                    else:
                        payload = json.loads(raw_line)
                        if not isinstance(payload, dict):
                            resp = {"ok": False, "error": "request must be a JSON object"}
                        else:
                            resp = self.handle_request(payload)
                except ValueError as exc:
                    resp = {"ok": False, "error": f"invalid JSON: {exc}"}
                except Exception as exc:
                    resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                try:
                    conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                except OSError:
                    pass
