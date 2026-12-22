"""Nothing heard or seen leaves the computer unless someone asked for it."""

import io
import json
import socket

import pytest

from src import detector, voice_assistant
from src.vision_bridge import MAX_REQUEST_CHARS, VisionBridgeServer
from src.voice_assistant import SharedDetectionState, VoiceAssistant


def test_google_listener_stays_off_unless_allowed(monkeypatch):
    monkeypatch.delenv(voice_assistant.GOOGLE_SPEECH_ENV, raising=False)
    monkeypatch.setattr(voice_assistant, "sr", object())
    assistant = VoiceAssistant(SharedDetectionState(), speech_output=None)
    assert assistant.start() is False
    assert not assistant.is_running


def test_gemini_key_is_not_in_the_address(monkeypatch):
    seen = {}

    def urlopen(req, timeout):
        seen["url"], seen["key"] = req.full_url, req.get_header("X-goog-api-key")
        text = json.dumps({"kind": "status"})
        return io.BytesIO(json.dumps({"candidates": [{"content": {"parts": [{"text": text}]}}]}).encode())

    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    monkeypatch.setattr(voice_assistant.urllib.request, "urlopen", urlopen)
    assert voice_assistant._parse_intent_with_gemini("how is it", ["pen"]).kind == "status"
    assert "secret-key" not in seen["url"]
    assert seen["key"] == "secret-key"


def test_ultralytics_reports_nothing():
    if detector.YOLO is None:
        pytest.skip("ultralytics is not installed")
    from ultralytics.utils import events

    assert events.enabled is False


def test_bridge_refuses_an_endless_request():
    srv = VisionBridgeServer(shared_state=SharedDetectionState(), port=0)
    assert srv.start()
    try:
        with socket.create_connection(("127.0.0.1", srv.bound_port), timeout=3.0) as sock:
            sock.sendall(b"x" * MAX_REQUEST_CHARS)  # and never a newline
            assert json.loads(sock.makefile("r").readline())["ok"] is False
    finally:
        srv.stop()
