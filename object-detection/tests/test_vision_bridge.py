"""Tests for the Stage 1 loopback webcam vision bridge."""

import json
import socket
from typing import Any, Dict

import numpy as np

import main
from config import AppConfig
from src.application import render_hud
from src.detector import Detection
from src.holding_logic import FocusTarget, HOLDING_HELD, assess_scene
from src.vision_bridge import VisionBridgeServer, serialize_scene_state
from src.voice_assistant import SharedDetectionState
from tests.test_holding_logic import _make_hand


def _query(port: int, payload: Dict[str, Any]) -> Dict[str, Any]:
    with socket.create_connection(("127.0.0.1", port), timeout=3.0) as sock:
        sock.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        data = sock.makefile("r", encoding="utf-8").readline()
    return json.loads(data)


def test_serialize_scene_state_includes_held_color_and_focus() -> None:
    state = SharedDetectionState()
    pen = Detection("pen", 0.91, (580, 340, 650, 440), color="black")
    cup = Detection("cup", 0.85, (100, 350, 220, 500), color="white")
    hand = _make_hand((620, 410), span=180.0)
    scene = assess_scene([pen, cup], [hand], (720, 1280), True, focus_target=FocusTarget(color="black", label="pen"))
    state.update_assessment(scene)

    snap = serialize_scene_state(state, camera_ready=True)
    assert snap["ok"] is True
    assert snap["camera_ready"] is True
    assert snap["hands_visible"] == 1
    assert snap["focus"]["active"] is True
    assert snap["focus"]["description"] == "black pen"
    assert snap["held"][0]["display_name"] == "black pen"
    assert snap["held"][0]["holding_state"] == HOLDING_HELD
    assert "held in hand: black pen" in snap["summary"]


def test_vision_bridge_tcp_roundtrip_ask_focus_and_quit() -> None:
    state = SharedDetectionState()
    pen = Detection("pen", 0.91, (580, 340, 650, 440), color="blue")
    hand = _make_hand((620, 410), span=180.0)
    scene = assess_scene([pen], [hand], (720, 1280), True)
    state.update_assessment(scene)

    srv = VisionBridgeServer(shared_state=state, host="127.0.0.1", port=0)
    assert srv.start() is True
    assert srv.bound_port is not None
    try:
        pong = _query(srv.bound_port, {"cmd": "ping"})
        assert pong["ok"] is True
        assert pong["running"] is True
        assert pong["camera_ready"] is False

        st = _query(srv.bound_port, {"cmd": "state"})
        assert st["ok"] is True
        assert st["hands_visible"] == 1

        ask_res = _query(srv.bound_port, {"cmd": "ask", "text": "Am I holding a blue pen?", "speak": False})
        assert ask_res["ok"] is True
        assert ask_res["intent"] == "check_holding"
        assert "holding" in ask_res["answer"].lower()
        assert state.snapshot_ui()["last_question"] == "Am I holding a blue pen?"

        foc = _query(srv.bound_port, {"cmd": "ask", "text": "Focus on blue pen", "speak": False})
        assert foc["ok"] is True
        assert state.get_focus().describe() == "blue pen"

        clr = _query(srv.bound_port, {"cmd": "clear_focus"})
        assert clr["ok"] is True
        assert state.get_focus().is_active is False

        bad = _query(srv.bound_port, {"cmd": "nope"})
        assert bad["ok"] is False

        bye = _query(srv.bound_port, {"cmd": "quit"})
        assert bye["ok"] is True
        assert state.should_exit() is True
    finally:
        srv.stop()


def test_cli_parses_bridge_flags(monkeypatch) -> None:
    import config

    monkeypatch.setenv("SANKALPA_VISION_PORT", "47888")
    assert config.AppConfig().vision_bridge_port == 47888

    parser = main.build_parser()
    args = parser.parse_args(["--bridge-port", "47700", "--no-bridge"])
    assert args.bridge_port == 47700
    assert args.no_bridge is True
    assert main.main(["--bridge-port", "99999"]) == 2
    assert config_default_voice() is False


def config_default_voice() -> bool:
    import config

    return config.AppConfig().voice_enabled_on_start


def test_render_hud_compact_without_qa_panel() -> None:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    state = SharedDetectionState()
    pen = Detection("pen", 0.90, (200, 180, 260, 280), color="black")
    hand = _make_hand((240, 240), span=120.0)
    scene = assess_scene([pen], [hand], (480, 640), True, focus_target=FocusTarget(color="black", label="pen"))
    state.update_assessment(scene)
    state.record_exchange("focus on black pen", "Focusing on black pen.")

    out = render_hud(frame=frame, assessment=scene, ui_snapshot=state.snapshot_ui(), fps=24.0, config=AppConfig())
    assert out.shape == frame.shape
    assert int(out[240, 320].sum()) == 0
