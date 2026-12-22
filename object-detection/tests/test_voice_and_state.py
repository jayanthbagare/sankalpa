"""Tests for SharedDetectionState thread safety, voice intent parsing, and TTS gating."""

import threading

from src.detector import Detection
from src.holding_logic import (
    FocusTarget,
    HOLDING_UNKNOWN,
    assess_scene,
)
from src.speech_output import SpeechOutput
from src.voice_assistant import SharedDetectionState, answer_intent, parse_intent, select_best_transcript
from tests.test_holding_logic import _make_hand


CLASSES = ("pen", "cup", "bottle", "cell phone", "computer mouse", "orange", "person")


def test_shared_detection_state_thread_safety() -> None:
    state = SharedDetectionState()
    errors = []

    pen = Detection("pen", 0.85, (560, 310, 650, 415), color="red")
    hand = _make_hand((640, 500), span=200.0)
    scene = assess_scene([pen], [hand], (720, 1280), True)

    def writer() -> None:
        try:
            for idx in range(250):
                state.update_assessment(scene)
                if idx % 5 == 0:
                    state.set_focus(FocusTarget(color="red", label="pen"))
                elif idx % 5 == 3:
                    state.clear_focus()
                state.record_exchange(f"q{idx}", f"a{idx}")
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def reader() -> None:
        try:
            for _ in range(300):
                ass, _ = state.get_assessment()
                snap = state.snapshot_ui()
                _ = state.get_focus()
                if ass is not None:
                    _ = ass.pen_holding_state
                assert "focus_text" in snap
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [
        threading.Thread(target=writer),
        threading.Thread(target=writer),
        threading.Thread(target=reader),
        threading.Thread(target=reader),
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5.0)
    assert errors == []


def test_required_and_compound_voice_intents() -> None:
    cases = {
        "Am I holding a pen?": ("check_holding", "pen", None, None, ()),
        "Is there a pen?": ("check_presence", "pen", None, None, ()),
        "How many pens can you see?": ("check_count", "pen", None, None, ()),
        "Are there two pens?": ("check_count", "pen", None, 2, ()),
        "Is my hand visible?": ("hand_visibility", None, None, None, ()),
        "What objects can you see?": ("list_objects", None, None, None, ()),
        "What are there on screen?": ("list_objects", None, None, None, ()),
        "Focus on the red pen": ("set_focus", "pen", "red", None, ()),
        "Focus on dark blue cell phone": ("set_focus", "cell phone", "blue", None, ()),
        "Clear focus": ("clear_focus", None, None, None, ()),
        "Remove focus": ("clear_focus", None, None, None, ()),
        "Turn off focus": ("clear_focus", None, None, None, ()),
        "Normal mode": ("clear_focus", None, None, None, ()),
        "Recalibrate mic": ("calibrate", None, None, None, ()),
        "Are there two markers?": ("check_count", "marker", None, 2, ()),
        "Focus on blue highlighter pen": ("set_focus", "marker", "blue", None, ()),
        "Is there an orange?": ("check_presence", "orange", None, None, ()),
        "Is there an orange pen?": ("check_presence", "pen", "orange", None, ()),
        "Is there a red pen and a blue pen?": (
            "check_presence",
            "pen",
            "red",
            None,
            (("red", "pen"), ("blue", "pen")),
        ),
    }
    for phrase, expected in cases.items():
        parsed = parse_intent(phrase, CLASSES)
        got = (
            parsed.kind,
            parsed.target_object,
            parsed.target_color,
            parsed.expected_count,
            parsed.extra_targets,
        )
        assert got == expected, f"{phrase!r} -> {parsed}"


def test_voice_answers_never_turn_unknown_into_yes_and_respect_state() -> None:
    # Edge-obscured pen close to hand -> holding_state == UNKNOWN -> must NOT answer "Yes"
    hand = _make_hand((80, 180), span=160.0)
    pen_edge = Detection("pen", 0.85, (2, 18, 90, 95), color="red")
    scene_unknown = assess_scene([pen_edge], [hand], (720, 1280), hand_detector_available=True)
    assert scene_unknown.pen_holding_state == HOLDING_UNKNOWN

    ans_unknown = answer_intent(parse_intent("Am I holding a pen?", CLASSES), scene_unknown)
    assert not ans_unknown.lower().startswith("yes")
    assert "cannot be sure" in ans_unknown.lower() or "obscured" in ans_unknown.lower()

    # Hand unavailable -> must NOT answer "Yes"
    scene_no_hand_mod = assess_scene([pen_edge], [], (720, 1280), hand_detector_available=False)
    ans_unavail = answer_intent(parse_intent("Am I holding a pen?", CLASSES), scene_no_hand_mod)
    assert not ans_unavail.lower().startswith("yes")
    assert "unavailable" in ans_unavail.lower()

    # Missing pen, visible hand
    scene_no_pen = assess_scene([], [hand], (720, 1280), hand_detector_available=True)
    assert answer_intent(parse_intent("Is there a pen?", CLASSES), scene_no_pen) == "No, I cannot detect a pen."
    assert "yes" in answer_intent(parse_intent("Is my hand visible?", CLASSES), scene_no_pen).lower()

    # Multiple pens + compound color answer
    p_red = Detection("pen", 0.9, (560, 310, 650, 415), color="red")
    p_blue = Detection("pen", 0.85, (200, 500, 290, 540), color="blue")
    scene_multi = assess_scene([p_red, p_blue], [_make_hand((640, 500), 200.0)], (720, 1280), True)
    assert answer_intent(parse_intent("How many pens can you see?", CLASSES), scene_multi) == "I can see 2 pens."
    ans_compound = answer_intent(parse_intent("Is there a red pen and a blue pen?", CLASSES), scene_multi)
    assert "1 red pen" in ans_compound and "1 blue pen" in ans_compound


def test_speech_output_repeat_suppression_tracks_question_and_state() -> None:
    tts = SpeechOutput(repeat_cooldown_s=5.0)
    sig_a = (("pen", 1), 0, True)
    sig_b = (("pen", 2), 0, True)

    assert tts.speak("I can see 1 pen.", state_signature=sig_a, question="what is on screen") is True
    # Identical answer + state + question inside cooldown -> suppressed
    assert tts.speak("I can see 1 pen.", state_signature=sig_a, question="what is on screen") is False
    # Different question with same answer -> NOT suppressed
    assert tts.speak("I can see 1 pen.", state_signature=sig_a, question="status") is True
    # State changed -> NOT suppressed
    assert tts.speak("I can see 1 pen.", state_signature=sig_b, question="what is on screen") is True


def test_select_best_transcript_recovers_domain_intent_from_alternatives() -> None:
    stt_dict = {
        "alternative": [
            {"transcript": "is there a pan", "confidence": 0.91},
            {"transcript": "is there a pen", "confidence": 0.88},
        ],
        "final": True,
    }
    assert select_best_transcript(stt_dict, ("pen", "pencil", "marker")) == "is there a pen"
    assert select_best_transcript({"alternative": [{"transcript": "hello world"}]}, CLASSES) == "hello world"
