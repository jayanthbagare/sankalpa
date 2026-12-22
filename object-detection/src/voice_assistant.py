"""Threaded voice assistant with intent recognition grounded in live detections."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import queue
import re
import threading
import time
from typing import Dict, List, Optional, Sequence, Tuple
import urllib.request

from config import CANONICAL_COLORS, CLASS_ALIASES, COLOR_ALIASES
from .color_detector import normalize_color_name
from .detector import ObjectDetector
from .holding_logic import (
    STATUS_HAND_UNAVAILABLE,
    STATUS_HELD,
    STATUS_UNCERTAIN,
    FocusTarget,
    ObjectHoldingResult,
    SceneAssessment,
)
from .speech_output import SpeechOutput

try:
    import speech_recognition as sr
except ImportError as exc:  # pragma: no cover - handled cleanly at runtime
    sr = None  # type: ignore[assignment]
    _SR_IMPORT_ERROR: Optional[Exception] = exc
else:
    _SR_IMPORT_ERROR = None


NUMBER_WORDS: Dict[str, int] = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


@dataclass(frozen=True)
class ParsedIntent:
    """Structured representation of a recognized spoken question or command."""

    kind: str  # exit | help | repeat | clear_focus | set_focus | list_colors | status | hand_visibility | list_objects | what_holding | check_holding | check_presence | check_count | unknown
    target_object: Optional[str] = None
    target_color: Optional[str] = None
    expected_count: Optional[int] = None
    extra_targets: Tuple[Tuple[Optional[str], Optional[str]], ...] = ()
    raw_text: str = ""


class SharedDetectionState:
    """Thread-safe container shared between the video loop and voice thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._assessment: Optional[SceneAssessment] = None
        self._updated_at: float = 0.0
        self._focus_target: FocusTarget = FocusTarget()
        self.voice_status: str = "Initializing..."
        self.last_question: str = ""
        self.last_answer: str = ""
        self.exit_requested: bool = False

    def set_focus(self, focus: FocusTarget) -> None:
        with self._lock:
            self._focus_target = focus
            if self._assessment is not None:
                self._assessment = self._assessment.with_focus(focus)

    def clear_focus(self) -> None:
        self.set_focus(FocusTarget())

    def get_focus(self) -> FocusTarget:
        with self._lock:
            return self._focus_target

    def update_assessment(self, assessment: SceneAssessment) -> None:
        with self._lock:
            self._assessment = assessment
            self._updated_at = time.monotonic()

    def get_assessment(self) -> Tuple[Optional[SceneAssessment], float]:
        with self._lock:
            return self._assessment, self._updated_at

    def set_voice_status(self, status: str) -> None:
        with self._lock:
            self.voice_status = status

    def record_exchange(self, question: str, answer: str) -> None:
        with self._lock:
            if question:
                self.last_question = question
            if answer:
                self.last_answer = answer

    def snapshot_ui(self) -> Dict[str, str]:
        with self._lock:
            return {
                "voice_status": self.voice_status,
                "last_question": self.last_question,
                "last_answer": self.last_answer,
                "focus_text": self._focus_target.describe(),
            }

    def request_exit(self) -> None:
        with self._lock:
            self.exit_requested = True

    def should_exit(self) -> bool:
        with self._lock:
            return self.exit_requested


def _singularize(word: str) -> str:
    """Simple English singular normalization for common object nouns."""
    w = word.strip().lower()
    if w in {"glasses", "sunglasses", "scissors", "keys", "headphones", "earbuds"}:
        return w
    if len(w) > 3 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("es") and w.endswith(("ses", "xes", "ches", "shes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("es"):
        return w[:-1]
    if len(w) > 2 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _article(noun: str) -> str:
    if noun in {"glasses", "sunglasses", "scissors", "keys", "headphones", "earbuds"}:
        return noun
    prefix = "an" if noun[:1].lower() in "aeiou" else "a"
    return f"{prefix} {noun}"


def _plural(noun: str, count: int) -> str:
    if count == 1:
        return f"1 {noun}"
    if noun in {"glasses", "sunglasses", "scissors", "keys", "headphones", "earbuds"}:
        return f"{count} {noun}"
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return f"{count} {noun}es"
    if noun.endswith("y") and len(noun) > 1 and noun[-2] not in "aeiou":
        return f"{count} {noun[:-1]}ies"
    return f"{count} {noun}s"


def extract_target_object(
    text: str,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
) -> Optional[str]:
    """Identify an object name mentioned in a user's spoken sentence."""
    cleaned = " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())
    if not cleaned:
        return None

    # Build lookup map from known classes + plural variants + aliases (longest match first).
    lookup: Dict[str, str] = {}
    for cls_name in known_classes:
        c = cls_name.lower()
        lookup[c] = c
        lookup[_singularize(c)] = c
        if not c.endswith("s"):
            lookup[c + "s"] = c
            if c.endswith(("s", "x", "ch", "sh")):
                lookup[c + "es"] = c
    for alias, canonical in aliases.items():
        a_low = alias.lower()
        c_low = canonical.lower()
        lookup[a_low] = c_low
        if not a_low.endswith("s"):
            lookup[a_low + "s"] = c_low

    for candidate in sorted(lookup.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(candidate)}\b", cleaned):
            return lookup[candidate]

    # Strip trailing location/filler phrases (only end-anchored `here`/`there` so "is there a ..." stays intact).
    trimmed = re.sub(
        r"\s+(?:right now|now|please|on screen|on the screen|in the screen|"
        r"in the frame|on camera|in front of you|in front of me|on the desk|on my desk|"
        r"on the table|in my hand)\b.*$|\s+(?:here|there)$",
        "",
        cleaned,
    ).strip()

    pattern = (
        r"\b(?:holding|see|seeing|detect|detecting|find|spot|is there|are there|have|"
        r"focus\s+on|focus|track\s+only|track|only\s+show|show\s+only|highlight\s+only|highlight)\s+"
        r"(?:(?:a|an|the|my|any|some|only|on|\d+|two|three|four|five)\s+)*([a-z][a-z\s]{1,28})$"
    )
    stop_words = {
        "anything",
        "something",
        "nothing",
        "everything",
        "object",
        "objects",
        "item",
        "items",
        "thing",
        "things",
        "one",
        "ones",
        "stuff",
        "color",
        "colors",
        "hand",
        "hands",
        "it",
        "this",
        "that",
        "there",
        "screen",
        "on",
        "at",
        "to",
        "in",
        "for",
        "with",
        "only",
        "all",
        "a",
        "an",
        "the",
        "my",
        "any",
        "some",
        "two",
        "three",
        "four",
        "five",
        "focused",
        "camera",
        "frame",
    }
    match = re.search(pattern, trimmed)
    if match:
        noun = _singularize(match.group(1).strip())
        if noun and noun not in stop_words:
            return aliases.get(noun, noun)

    return None


def extract_color_and_target(
    text: str,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
    color_aliases: Dict[str, str] = COLOR_ALIASES,
) -> Tuple[Optional[str], Optional[str]]:
    """Extract an optional color constraint and multi-word object target from speech."""
    cleaned = " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())
    if not cleaned:
        return None, None

    color_lookup: Dict[str, str] = {c.lower(): c.lower() for c in CANONICAL_COLORS}
    for alias, canonical in color_aliases.items():
        color_lookup[alias.lower()] = normalize_color_name(canonical) or canonical.lower()

    matched_color: Optional[str] = None
    matched_token: Optional[str] = None
    for token in sorted(color_lookup.keys(), key=len, reverse=True):
        if re.search(rf"\b{re.escape(token)}\b", cleaned):
            matched_color = color_lookup[token]
            matched_token = token
            break

    if matched_color and matched_token:
        stripped = re.sub(
            rf"\b(?:(?:light|dark|bright|pale|deep)\s+)?{re.escape(matched_token)}\b",
            " ",
            cleaned,
        )
        stripped = " ".join(stripped.split())
        target_obj = extract_target_object(stripped, known_classes, aliases=aliases)

        # "orange" is both a color word and a fruit class; only treat bare "orange"
        # as a fruit when no other object/color/focus cue is present.
        if matched_color == "orange" and target_obj is None:
            if not re.search(r"\b(color|colors|focus|highlight|track|only|items?|objects?|ones?|things?)\b", cleaned):
                return None, "orange"

        return matched_color, target_obj

    return None, extract_target_object(cleaned, known_classes, aliases=aliases)


def extract_compound_targets(
    text: str,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
    color_aliases: Dict[str, str] = COLOR_ALIASES,
) -> Tuple[Tuple[Optional[str], Optional[str]], ...]:
    """Parse multiple color/object clauses connected by 'and' or 'or'."""
    cleaned = " ".join(re.sub(r"[^a-z0-9\s]", " ", text.lower()).split())
    if not re.search(r"\b(?:and|or)\b", cleaned):
        return ()

    parts = [p.strip() for p in re.split(r"\b(?:and|or)\b", cleaned) if p.strip()]
    if len(parts) < 2:
        return ()

    parsed: List[Tuple[Optional[str], Optional[str]]] = []
    for part in parts:
        c, obj = extract_color_and_target(part, known_classes, aliases=aliases, color_aliases=color_aliases)
        if c is not None or obj is not None:
            parsed.append((c, obj))

    if len(parsed) < 2:
        return ()

    # Propagate trailing object label backward for phrases like "a red and blue pen".
    last_obj: Optional[str] = None
    propagated: List[Tuple[Optional[str], Optional[str]]] = []
    for c, obj in reversed(parsed):
        if obj is not None:
            last_obj = obj
        elif c is not None and last_obj is not None:
            obj = last_obj
        propagated.append((c, obj))
    propagated.reverse()

    unique: List[Tuple[Optional[str], Optional[str]]] = []
    for item in propagated:
        if item not in unique:
            unique.append(item)
    return tuple(unique) if len(unique) >= 2 else ()


def _extract_expected_count(text: str) -> Optional[int]:
    cleaned = text.lower()
    digit_match = re.search(r"\b(\d+)\b", cleaned)
    if digit_match:
        return int(digit_match.group(1))
    for word, val in NUMBER_WORDS.items():
        if word in {"a", "an"}:
            continue
        if re.search(rf"\b{word}\b", cleaned):
            return val
    return None


def parse_intent(
    text: str,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
    gemini_fallback: bool = False,
    gemini_model: str = "gemini-2.5-flash",
) -> ParsedIntent:
    """Parse spoken text into a deterministic intent (with optional Gemini fallback)."""
    raw = " ".join(text.strip().split())
    low = re.sub(r"[^a-z0-9\s]", " ", raw.lower())
    low = " ".join(low.split())
    if not low:
        return ParsedIntent(kind="unknown", raw_text=raw)

    # 1. Exit command
    if re.search(r"\b(quit|exit|close app|close program|stop program|goodbye|bye|shut down)\b", low):
        return ParsedIntent(kind="exit", raw_text=raw)

    # 2. Help / Repeat / Mic recalibrate
    if re.search(r"\b(help|what can i ask|what commands|what can you do)\b", low):
        return ParsedIntent(kind="help", raw_text=raw)
    if re.search(r"\b(repeat|say that again|say again|what did you say)\b", low):
        return ParsedIntent(kind="repeat", raw_text=raw)
    if re.search(r"\b(?:recalibrate|calibrate\s+(?:the\s+)?mic(?:rophone)?|reset\s+mic)\b", low):
        return ParsedIntent(kind="calibrate", raw_text=raw)

    # 3. Clear / remove focus (checked before list_objects because "show all objects" overlaps)
    if re.search(
        r"\b(?:clear\s+(?:the\s+)?focus|remove\s+(?:the\s+)?focus|reset\s+(?:the\s+)?focus|"
        r"turn\s+off\s+(?:the\s+)?focus|disable\s+(?:the\s+)?focus|stop\s+focusing|"
        r"unfocus|exit\s+focus|cancel\s+focus|no\s+focus|normal\s+mode|"
        r"show\s+all(?:\s+(?:colors?|objects?|items?|things?|everything))?|show\s+everything)\b",
        low,
    ):
        return ParsedIntent(kind="clear_focus", raw_text=raw)

    target_color, target_obj = extract_color_and_target(low, known_classes, aliases=aliases)
    compound_targets = extract_compound_targets(low, known_classes, aliases=aliases)
    expected_count = _extract_expected_count(low)

    # 4. Set color / object focus ("focus on the red pen", "track only blue bottle", "focus on red")
    if re.search(
        r"\b(?:focus(?:\s+on)?|only\s+(?:focus(?:\s+on)?|show|track|highlight|detect)|"
        r"track\s+only|show\s+only|highlight(?:\s+only)?|lock\s+on(?:\s+to)?)\b",
        low,
    ) or (
        re.search(r"\btrack\s+(?:the|a|an)\b", low)
        and (target_color is not None or target_obj is not None)
    ):
        if target_color is not None or target_obj is not None or "focus" in low:
            return ParsedIntent(
                kind="set_focus",
                target_object=target_obj,
                target_color=target_color,
                raw_text=raw,
            )

    # 5. Color queries ("what colors can you see?", "what color is the pen?", "what color am I holding?")
    if re.search(r"\b(what|which)\s+colors?\b", low) or re.search(r"\bcolor\s+of\b", low):
        return ParsedIntent(
            kind="list_colors",
            target_object=target_obj,
            target_color=target_color,
            raw_text=raw,
        )

    # 6. Hand visibility (do not steal object-in-hand queries like "can you see a pen in my hand?")
    if (
        re.search(r"\b(hand|hands)\b", low)
        and re.search(r"\b(visible|see|seeing|detect|show|showing|there|how many)\b", low)
        and not re.search(r"\b(holding|hold|in my hand|in hand|grasping|grabbing)\b", low)
    ):
        return ParsedIntent(kind="hand_visibility", raw_text=raw)

    # 7. General status
    if re.search(r"\b(status|summary|report|what is happening|what s happening)\b", low):
        return ParsedIntent(kind="status", raw_text=raw)

    # 8. List all visible objects on screen (broad natural English coverage)
    if re.search(
        r"\b(?:"
        r"(?:what|which)\s+(?:all\s+)?(?:objects?|things?|items?|stuff)\b|"
        r"(?:what|anything|everything)\s+(?:is|are|s)?\s*(?:there\s+)?(?:on|in)\s+(?:the\s+)?(?:screen|camera|frame|view)\b|"
        r"(?:what|anything|everything)\s+(?:is|are|s)\s+(?:there|visible|in front of (?:you|me|the camera))\b|"
        r"(?:what\s+(?:do|can|are)\s+you\s+(?:see|seeing|detect|detecting|spot|finding))|"
        r"(?:tell\s+me|show\s+me|describe)\s+(?:what\s+you\s+see|what\s+is\s+on\s+(?:the\s+)?screen|the\s+screen|the\s+scene)|"
        r"list\s+(?:all\s+)?(?:objects?|items?|things?|everything)|"
        r"(?:can|do)\s+you\s+see\s+(?:anything|something|everything)"
        r")\b",
        low,
    ):
        return ParsedIntent(kind="list_objects", raw_text=raw)

    # 9. Holding queries ("am I holding a red pen?", "what am I holding?", "am I holding it?")
    if re.search(r"\b(holding|hold|in my hand|in hand|grasping|grabbing)\b", low):
        if target_obj is None and target_color is None and not compound_targets:
            if re.search(r"\b(it|that|focused)\b", low) and not re.search(r"\bwhat\b", low):
                return ParsedIntent(kind="check_holding", raw_text=raw)
            return ParsedIntent(kind="what_holding", raw_text=raw)
        first_c, first_o = compound_targets[0] if compound_targets else (target_color, target_obj)
        return ParsedIntent(
            kind="check_holding",
            target_object=first_o,
            target_color=first_c,
            extra_targets=compound_targets,
            raw_text=raw,
        )

    # 10. Quantity queries ("are there two red pens?", "how many blue cups?", "how many objects?")
    if re.search(r"\bhow many\b", low) or (
        expected_count is not None and (target_obj is not None or target_color is not None or bool(compound_targets))
    ):
        if target_obj is None and target_color is None and not compound_targets and re.search(r"\b(objects?|items?|things?)\b", low):
            return ParsedIntent(kind="list_objects", raw_text=raw)
        first_c, first_o = compound_targets[0] if compound_targets else (target_color, target_obj)
        return ParsedIntent(
            kind="check_count",
            target_object=first_o,
            target_color=first_c,
            expected_count=expected_count,
            extra_targets=compound_targets,
            raw_text=raw,
        )

    # 11. Presence queries ("is there a red pen?", "do you see a blue phone?", "is it visible?")
    if (target_obj is not None or target_color is not None or bool(compound_targets)) and re.search(
        r"\b(is there|are there|can you see|do you see|detect|find|spot|look for|see a|see any)\b",
        low,
    ):
        first_c, first_o = compound_targets[0] if compound_targets else (target_color, target_obj)
        return ParsedIntent(
            kind="check_presence",
            target_object=first_o,
            target_color=first_c,
            extra_targets=compound_targets,
            raw_text=raw,
        )

    if target_obj is None and target_color is None and re.search(
        r"\b(?:is|can\s+you\s+see|do\s+you\s+see)\s+(?:it|that)\b", low
    ):
        return ParsedIntent(kind="check_presence", raw_text=raw)

    # Even a bare mention like "red pen?" or "cell phone" checks presence.
    if target_obj is not None or target_color is not None or bool(compound_targets):
        first_c, first_o = compound_targets[0] if compound_targets else (target_color, target_obj)
        return ParsedIntent(
            kind="check_presence",
            target_object=first_o,
            target_color=first_c,
            extra_targets=compound_targets,
            raw_text=raw,
        )

    # 9. Optional Gemini NLU fallback ONLY when rule-based parsing could not classify
    if gemini_fallback and os.environ.get("GEMINI_API_KEY"):
        parsed = _parse_intent_with_gemini(raw, known_classes, model=gemini_model)
        if parsed is not None:
            return parsed

    return ParsedIntent(kind="unknown", raw_text=raw)


def _parse_intent_with_gemini(
    text: str,
    known_classes: Sequence[str],
    model: str = "gemini-2.5-flash",
) -> Optional[ParsedIntent]:
    """Optional natural-language intent classifier using Gemini REST API."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    prompt = (
        "Classify the user's computer-vision question into JSON with keys: "
        "kind (one of: exit, help, repeat, clear_focus, set_focus, list_colors, status, "
        "hand_visibility, list_objects, what_holding, check_holding, check_presence, check_count, unknown), "
        "target_object (lowercase string or null), target_color (lowercase color name or null), expected_count (int or null). "
        f"Known object classes include: {', '.join(known_classes[:40])}. "
        f"User utterance: {json.dumps(text)}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.0, "responseMimeType": "application/json"},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        # In a header, not the address: addresses end up in logs and proxies.
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        candidate_text = body["candidates"][0]["content"]["parts"][0]["text"]
        data = json.loads(candidate_text)
        kind = str(data.get("kind", "unknown"))
        if kind not in {
            "exit",
            "help",
            "repeat",
            "clear_focus",
            "set_focus",
            "list_colors",
            "status",
            "hand_visibility",
            "list_objects",
            "what_holding",
            "check_holding",
            "check_presence",
            "check_count",
            "unknown",
        }:
            return None
        target = data.get("target_object")
        target_str = str(target).strip().lower() if isinstance(target, str) and target.strip() else None
        raw_color = data.get("target_color")
        color_str = normalize_color_name(raw_color) if isinstance(raw_color, str) else ""
        count = data.get("expected_count")
        count_int = int(count) if isinstance(count, int) and count >= 0 else None
        return ParsedIntent(
            kind=kind,
            target_object=target_str,
            target_color=color_str or None,
            expected_count=count_int,
            raw_text=text,
        )
    except Exception:
        return None


def _format_object_list(counts: Dict[str, int]) -> str:
    if not counts:
        return "no objects"
    items = [_plural(name, cnt) for name, cnt in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _describe_target(target_color: Optional[str], target_object: Optional[str], with_article: bool = False) -> str:
    if target_color and target_object:
        phrase = f"{target_color} {target_object}"
        return _article(phrase) if with_article else phrase
    if target_color:
        return f"any {target_color} object" if with_article else f"{target_color} objects"
    if target_object:
        return _article(target_object) if with_article else target_object
    return "any object" if with_article else "objects"


def _matching_results(
    assessment: SceneAssessment,
    target_color: Optional[str],
    target_object: Optional[str],
) -> List[ObjectHoldingResult]:
    flt = FocusTarget(color=target_color, label=target_object)
    return [r for r in assessment.object_results if flt.matches(r.detection)]


def _describe_results(results: Sequence[ObjectHoldingResult]) -> str:
    counts: Dict[str, int] = {}
    for r in results:
        key = r.detection.display_name
        counts[key] = counts.get(key, 0) + 1
    return _format_object_list(counts)


def _resolve_target_with_focus(
    intent: ParsedIntent,
    assessment: SceneAssessment,
) -> Tuple[Optional[str], Optional[str]]:
    if intent.target_object is None and intent.target_color is None and assessment.focus_target.is_active:
        return assessment.focus_target.color, assessment.focus_target.label
    return intent.target_color, intent.target_object


def answer_intent(
    intent: ParsedIntent,
    assessment: Optional[SceneAssessment],
    detector: Optional[ObjectDetector] = None,
    last_answer: str = "",
) -> str:
    """Produce a grounded spoken answer using only the latest live detections."""
    if intent.kind == "exit":
        return "Stopping the detection system. Goodbye."

    if intent.kind == "help":
        return (
            "You can ask: what is on screen, focus on the red pen, show all, "
            "am I holding the blue pen, what am I holding, what colors do you see, "
            "is my hand visible, or say quit."
        )

    if intent.kind == "repeat":
        return last_answer or "I have not answered any question yet."

    if intent.kind == "calibrate":
        return "Recalibrating microphone for clearer hearing."

    if intent.kind == "clear_focus":
        return "Focus cleared. Showing all objects normally."

    if intent.kind == "set_focus":
        focus = FocusTarget(color=intent.target_color, label=intent.target_object)
        if not focus.is_active:
            return "Tell me which color or object to focus on, such as focus on the red pen."

        if detector is not None and focus.label and focus.label not in detector.classes:
            try:
                added, _ = detector.add_class(focus.label)
                if added:
                    return f"Focusing on {focus.describe()}. I started scanning for {focus.label}. Please ask again in a moment."
            except Exception:
                pass

        if assessment is None:
            return f"Focusing on {focus.describe()}."

        matches = _matching_results(assessment, focus.color, focus.label)
        dimmed_count = len(assessment.detections) - len(matches)
        held = [r for r in matches if r.status == STATUS_HELD]
        if held:
            suffix = f" ({dimmed_count} other dimmed)" if dimmed_count > 0 else ""
            return f"Focusing on {focus.describe()}. I see {_describe_results(matches)}, and you are holding it{suffix}."
        if matches:
            note = "; other items are dimmed." if dimmed_count > 0 else "."
            return f"Focusing on {focus.describe()}. I can see {_describe_results(matches)}{note}"
        note = f" {dimmed_count} other {'item is' if dimmed_count == 1 else 'items are'} dimmed." if dimmed_count > 0 else ""
        return f"Focusing on {focus.describe()}. None are visible right now.{note}"

    if assessment is None:
        return "The camera is still warming up. Please ask again in a moment."

    if intent.kind == "hand_visibility":
        if not assessment.hand_detector_available:
            return "Hand detection is currently unavailable, so I cannot see your hands."
        count = len(assessment.hands)
        if count == 0:
            return "No, I cannot see your hand right now."
        if count == 1:
            note = " though it looks partially obscured" if assessment.hands[0].partially_obscured else ""
            return f"Yes, I can see one hand{note}."
        return f"Yes, I can see {count} hands."

    if intent.kind == "list_colors":
        t_color, t_obj = _resolve_target_with_focus(intent, assessment)
        if "holding" in intent.raw_text.lower() and t_obj is None:
            if not assessment.held_objects:
                return "You do not appear to be holding any object right now."
            return f"You appear to be holding {_describe_results(assessment.held_objects)}."
        if t_obj or t_color:
            matches = _matching_results(assessment, t_color, t_obj)
            if not matches:
                return f"No, I cannot detect {_describe_target(t_color, t_obj, with_article=True)}."
            return f"I can see {_describe_results(matches)}."
        if not assessment.detections:
            return "I cannot detect any objects right now."
        counts = assessment.colored_counts or assessment.object_counts
        return f"I can see {_format_object_list(counts)}."

    if intent.kind == "list_objects":
        if not assessment.detections:
            return "I cannot detect any objects right now."
        if assessment.focus_target.is_active:
            focused = assessment.focused_results
            dimmed = assessment.dimmed_results
            dim_note = f"{len(dimmed)} other dimmed {'item' if len(dimmed) == 1 else 'items'}"
            if focused and dimmed:
                return f"Focused on {assessment.focus_target.describe()}: I can see {_describe_results(focused)}, with {dim_note}."
            if focused:
                return f"Focused on {assessment.focus_target.describe()}: I can see {_describe_results(focused)}."
            return f"Focused on {assessment.focus_target.describe()}: none visible right now ({dim_note} on screen)."
        counts = assessment.colored_counts or assessment.object_counts
        return f"I can see {_format_object_list(counts)}."

    if intent.kind == "what_holding":
        if not assessment.hand_detector_available:
            if assessment.detections:
                counts = assessment.colored_counts or assessment.object_counts
                return (
                    f"I can see {_format_object_list(counts)}, "
                    "but hand detection is unavailable so I cannot tell what you are holding."
                )
            return "Hand detection is unavailable and I cannot detect any objects."
        if assessment.held_objects:
            return f"You appear to be holding {_describe_results(assessment.held_objects)}."
        if assessment.uncertain_objects:
            names = sorted({r.detection.display_name for r in assessment.uncertain_objects})
            joined = " or ".join(_article(name) for name in names)
            return (
                f"You might be holding {joined}, but your hand or the object is partially obscured, "
                "so I cannot be certain."
            )
        if not assessment.hands:
            return "No, your hand is not visible, so I cannot see you holding anything."
        return "No, you do not appear to be holding any detected object."

    if intent.kind == "check_holding":
        if len(intent.extra_targets) >= 2:
            if not assessment.hand_detector_available:
                return "Hand detection is unavailable, so I cannot tell which object you are holding."
            held_descs: List[str] = []
            unknown_descs: List[str] = []
            seen_not_held: List[str] = []
            missing_descs: List[str] = []
            for tc, to in intent.extra_targets:
                if detector is not None and to and to not in detector.classes:
                    try:
                        detector.add_class(to)
                    except Exception:
                        pass
                sub = _matching_results(assessment, tc, to)
                label = _describe_target(tc, to, with_article=False)
                if not sub:
                    missing_descs.append(label)
                elif any(r.status == STATUS_HELD for r in sub):
                    held_descs.append(_article(label))
                elif any(r.status == STATUS_UNCERTAIN for r in sub):
                    unknown_descs.append(label)
                else:
                    seen_not_held.append(label)
            if held_descs:
                parts = [f"Yes, you are holding {', '.join(held_descs)}"]
                if unknown_descs:
                    parts.append(f"holding status for {', '.join(unknown_descs)} is uncertain")
                return "; ".join(parts) + "."
            if unknown_descs:
                return f"I cannot be certain whether you are holding {', '.join(unknown_descs)}."
            if seen_not_held:
                return f"No, I see {', '.join(seen_not_held)}, but none appear to be held."
            return f"No, I cannot detect any {' or '.join(missing_descs)}."

        t_color, t_obj = _resolve_target_with_focus(intent, assessment)
        if t_obj is None and t_color is None:
            return answer_intent(ParsedIntent(kind="what_holding", raw_text=intent.raw_text), assessment, detector=detector, last_answer=last_answer)
        if detector is not None and t_obj and t_obj not in detector.classes:
            try:
                added, _ = detector.add_class(t_obj)
                if added:
                    return f"I have started scanning for {_article(t_obj)}. Please ask again in a moment."
            except Exception:
                pass

        target_focus = FocusTarget(color=t_color, label=t_obj)
        desc_plain = _describe_target(t_color, t_obj, with_article=False)
        desc_article = _describe_target(t_color, t_obj, with_article=True)
        matches = _matching_results(assessment, t_color, t_obj)

        if not matches:
            if assessment.held_objects:
                return f"No, I cannot detect {desc_article}. (You appear to be holding {_describe_results(assessment.held_objects)}.)"
            return f"No, I cannot detect {desc_article}."
        if any(r.status == STATUS_HAND_UNAVAILABLE for r in matches):
            return (
                f"I can see {desc_article}, but hand detection is unavailable, "
                "so I cannot determine whether you are holding it."
            )
        if any(r.status == STATUS_HELD for r in matches):
            return f"Yes, you are holding {desc_article}."
        if any(r.status == STATUS_UNCERTAIN for r in matches):
            return (
                f"I can see {desc_article} near your hand, but part of your hand or the {desc_plain} "
                "is obscured or grip evidence is unclear, so I cannot be sure."
            )
        other_held = [r for r in assessment.held_objects if not target_focus.matches(r.detection)]
        if other_held:
            return f"No, you are holding {_describe_results(other_held)}, while the {desc_plain} does not appear to be held."
        return f"I can see {desc_article}, but it does not appear to be held."

    if intent.kind in {"check_presence", "check_count"}:
        if len(intent.extra_targets) >= 2 and intent.expected_count is None:
            found_parts: List[str] = []
            missing_parts: List[str] = []
            for tc, to in intent.extra_targets:
                if detector is not None and to and to not in detector.classes:
                    try:
                        detector.add_class(to)
                    except Exception:
                        pass
                sub = _matching_results(assessment, tc, to)
                unit = _describe_target(tc, to, with_article=False)
                if sub:
                    found_parts.append(_plural(unit, len(sub)))
                else:
                    missing_parts.append(unit)
            if found_parts and not missing_parts:
                return f"Yes, I can see {' and '.join(found_parts)}."
            if found_parts and missing_parts:
                return f"I can see {' and '.join(found_parts)}, but I cannot detect any {' or '.join(missing_parts)}."
            return f"No, I cannot detect any {' or '.join(missing_parts)}."

        t_color, t_obj = _resolve_target_with_focus(intent, assessment)
        if not t_obj and not t_color:
            if not assessment.detections:
                return "I cannot detect any objects right now."
            counts = assessment.colored_counts or assessment.object_counts
            return f"I can see {_format_object_list(counts)}."

        if detector is not None and t_obj and t_obj not in detector.classes:
            try:
                added, _ = detector.add_class(t_obj)
                if added:
                    return f"I added {_article(t_obj)} to the detector. Please ask again in a moment."
            except Exception:
                pass

        matches = _matching_results(assessment, t_color, t_obj)
        count = len(matches)
        unit_label = _describe_target(t_color, t_obj, with_article=False)
        if t_color and not t_obj:
            unit_label = f"{t_color} object"
        with_art = _describe_target(t_color, t_obj, with_article=True)

        if intent.kind == "check_count" and intent.expected_count is not None:
            if count == intent.expected_count:
                return f"Yes, I can see {_plural(unit_label, count)}."
            if count == 0:
                return f"No, I cannot detect any {unit_label}."
            return f"No, I can see {_plural(unit_label, count)} instead of {intent.expected_count}."

        if count == 0:
            return f"No, I cannot detect {with_art}."
        if count == 1:
            return f"Yes, I can see {_describe_results(matches)}."
        return f"I can see {_plural(unit_label, count)}."

    if intent.kind == "status":
        parts: List[str] = []
        if assessment.focus_target.is_active:
            parts.append(f"Focused on {assessment.focus_target.describe()}")
        if assessment.detections:
            if assessment.focus_target.is_active:
                focused = assessment.focused_results
                dimmed = assessment.dimmed_results
                if focused:
                    parts.append(f"I can see {_describe_results(focused)}")
                else:
                    parts.append(f"no {assessment.focus_target.describe()} visible")
                if dimmed:
                    parts.append(f"{len(dimmed)} other dimmed")
            else:
                counts = assessment.colored_counts or assessment.object_counts
                parts.append(f"I can see {_format_object_list(counts)}")
        else:
            parts.append("No objects detected")

        if not assessment.hand_detector_available:
            parts.append("hand detection is unavailable")
        elif assessment.hands:
            parts.append(f"{len(assessment.hands)} hand{'s' if len(assessment.hands) != 1 else ''} visible")
        else:
            parts.append("no hands visible")

        if assessment.held_objects:
            parts.append(f"holding {_describe_results(assessment.held_objects)}")
        elif assessment.uncertain_objects:
            parts.append(f"uncertain holding for {_describe_results(assessment.uncertain_objects)}")
        return ". ".join(parts) + "."

    return (
        "Sorry, I did not understand that question. Try asking what is on screen, "
        "focus on a color like focus on the red pen, or whether you are holding an item."
    )


def select_best_transcript(
    stt_response: object,
    known_classes: Sequence[str],
    aliases: Dict[str, str] = CLASS_ALIASES,
) -> str:
    """Choose the best domain-valid hypothesis when Google STT returns alternatives."""
    if isinstance(stt_response, str):
        return stt_response.strip()
    if not isinstance(stt_response, dict):
        return ""
    alts = stt_response.get("alternative")
    if not isinstance(alts, list) or not alts:
        return ""

    candidates: List[str] = []
    for entry in alts[:5]:
        if isinstance(entry, dict):
            txt = str(entry.get("transcript", "")).strip()
            if txt:
                candidates.append(txt)
    if not candidates:
        return ""

    known_set = {c.lower() for c in known_classes} | {k.lower() for k in aliases}
    alias_targets = {v.lower() for v in aliases.values()}
    known_and_aliased = known_set | alias_targets

    best_cand = candidates[0]
    best_rank = -1
    for cand in candidates:
        parsed = parse_intent(cand, known_classes=known_classes, aliases=aliases, gemini_fallback=False)
        if parsed.kind == "unknown":
            rank = 0
        elif parsed.target_object is not None and parsed.target_object in known_and_aliased:
            rank = 3
        elif parsed.kind in {
            "set_focus",
            "clear_focus",
            "what_holding",
            "list_objects",
            "list_colors",
            "hand_visibility",
            "status",
            "exit",
            "help",
            "repeat",
            "calibrate",
        }:
            rank = 2
        elif parsed.target_color is not None or parsed.target_object is not None:
            rank = 1
        else:
            rank = 1

        if rank > best_rank:
            best_rank = rank
            best_cand = cand
            if best_rank == 3:
                break
    return best_cand


# Room audio must not leave the computer by accident: see VoiceAssistant.start().
GOOGLE_SPEECH_ENV = "SANKALPA_ALLOW_GOOGLE_SPEECH"


class VoiceAssistant:
    """Background voice listener using SpeechRecognition and pipelined async STT."""

    def __init__(
        self,
        shared_state: SharedDetectionState,
        speech_output: SpeechOutput,
        detector: Optional[ObjectDetector] = None,
        enabled: bool = True,
        listen_timeout_s: float = 1.0,
        phrase_time_limit_s: float = 6.0,
        ambient_adjust_s: float = 0.4,
        pause_threshold_s: float = 0.72,
        echo_guard_s: float = 0.28,
        mic_device_index: Optional[int] = None,
        enable_gemini_fallback: bool = False,
        gemini_model: str = "gemini-2.5-flash",
        energy_min: float = 75.0,
        energy_max: float = 260.0,
        language: str = "en-US",
    ) -> None:
        self.shared_state = shared_state
        self.speech_output = speech_output
        self.detector = detector
        self.listen_timeout_s = listen_timeout_s
        self.phrase_time_limit_s = phrase_time_limit_s
        self.ambient_adjust_s = ambient_adjust_s
        self.pause_threshold_s = pause_threshold_s
        self.echo_guard_s = echo_guard_s
        self.mic_device_index = mic_device_index
        self.enable_gemini_fallback = enable_gemini_fallback
        self.gemini_model = gemini_model
        self.energy_min = energy_min
        self.energy_max = energy_max
        self.language = language

        self._enabled = enabled
        self._enabled_lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._recalibrate_event = threading.Event()
        self._audio_queue: queue.Queue[Optional[Tuple[object, float]]] = queue.Queue(maxsize=2)
        self._thread: Optional[threading.Thread] = None
        self._stt_thread: Optional[threading.Thread] = None
        self._recognizer = None
        self._mic_failed: bool = False
        self.available: bool = False

    @property
    def is_enabled(self) -> bool:
        with self._enabled_lock:
            return self._enabled

    @property
    def is_running(self) -> bool:
        """True if the background microphone capture thread has been started."""
        return self._thread is not None and self._thread.is_alive()

    def set_enabled(self, enabled: bool) -> None:
        with self._enabled_lock:
            self._enabled = enabled
        if self._mic_failed:
            return
        if enabled:
            self.shared_state.set_voice_status("Listening..." if self.available else "Starting mic...")
        else:
            self.shared_state.set_voice_status("Muted (Press V)")

    def toggle(self) -> bool:
        new_val = not self.is_enabled
        self.set_enabled(new_val)
        return new_val

    def request_recalibrate(self) -> None:
        """Schedule a fast ambient-noise recalibration on the active mic stream."""
        self._recalibrate_event.set()

    def start(self) -> bool:
        """Start the background mic capture and STT recognition threads."""
        if self._thread is not None and self._thread.is_alive():
            return self.available

        if os.environ.get(GOOGLE_SPEECH_ENV) != "1":
            self.available = False
            self._mic_failed = True
            self.shared_state.set_voice_status("Off (Sankalpa listens)")
            print(
                f"[INFO] This listener sends microphone audio to Google, so it stays off unless {GOOGLE_SPEECH_ENV}=1. "
                "Sankalpa's own listener works on this computer."
            )
            return False

        if sr is None:
            self.available = False
            self._mic_failed = True
            self.shared_state.set_voice_status(f"Unavailable (missing SpeechRecognition: {_SR_IMPORT_ERROR})")
            return False

        self._stop_event.clear()
        self._recalibrate_event.clear()
        self._stt_thread = threading.Thread(target=self._stt_loop, name="voice-stt-worker", daemon=True)
        self._stt_thread.start()
        self._thread = threading.Thread(target=self._listen_loop, name="voice-assistant", daemon=True)
        self._thread.start()
        return True

    def _enqueue_audio(self, audio: object) -> None:
        item = (audio, time.monotonic())
        while self._audio_queue.full():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self._audio_queue.put_nowait(item)
        except queue.Full:
            pass

    def _stt_loop(self) -> None:
        """Process captured phrases asynchronously so the microphone never misses the next phrase."""
        assert sr is not None
        while not self._stop_event.is_set():
            try:
                item = self._audio_queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if item is None:
                break
            audio, captured_at = item
            if self._stop_event.is_set() or not self.is_enabled:
                continue
            if (time.monotonic() - captured_at) > 8.0:
                continue
            rec = self._recognizer
            if rec is None:
                continue
            self._process_audio(rec, audio)
            if not self._stop_event.is_set():
                if not self.is_enabled:
                    self.shared_state.set_voice_status("Muted (Press V)")
                elif self.speech_output.is_actively_speaking(self.echo_guard_s):
                    self.shared_state.set_voice_status("Speaking...")
                elif self.available:
                    self.shared_state.set_voice_status("Listening...")

    def _open_microphone(self):
        assert sr is not None
        try:
            if self.mic_device_index is not None:
                return sr.Microphone(device_index=self.mic_device_index, sample_rate=16000)
            return sr.Microphone(sample_rate=16000)
        except Exception:
            if self.mic_device_index is not None:
                return sr.Microphone(device_index=self.mic_device_index)
            return sr.Microphone()

    def _calibrate_threshold(self, recognizer, source, duration: float) -> float:
        recognizer.adjust_for_ambient_noise(source, duration=duration)
        clamped = min(
            self.energy_max,
            max(self.energy_min, float(recognizer.energy_threshold)),
        )
        recognizer.energy_threshold = clamped
        return clamped

    def _listen_loop(self) -> None:
        assert sr is not None
        recognizer = sr.Recognizer()
        # Disable in-utterance dynamic threshold adjustment because loud spoken words
        # inside SpeechRecognition._listen() inflate energy_threshold >1500 and make
        # the recognizer deaf to all follow-up questions after the first one.
        recognizer.dynamic_energy_threshold = False
        recognizer.pause_threshold = self.pause_threshold_s
        recognizer.phrase_threshold = 0.18
        recognizer.non_speaking_duration = min(0.38, max(0.20, self.pause_threshold_s * 0.52))
        self._recognizer = recognizer

        if not self.is_enabled:
            self.shared_state.set_voice_status("Muted (Press V)")

        opened_once = False
        consecutive_errors = 0

        while not self._stop_event.is_set():
            if not self.is_enabled:
                time.sleep(0.12)
                continue

            # Keep ONE microphone stream open while listening so words are never
            # clipped every second by closing and reopening PyAudio.
            try:
                microphone = self._open_microphone()
                with microphone as source:
                    self.shared_state.set_voice_status("Calibrating mic...")
                    base_energy = self._calibrate_threshold(recognizer, source, duration=self.ambient_adjust_s)
                    opened_once = True
                    consecutive_errors = 0
                    self.available = True
                    self._mic_failed = False
                    print(f"[VOICE] Microphone ready ({source.SAMPLE_RATE} Hz, threshold={base_energy:.0f}).")

                    idle_timeouts = 0
                    while not self._stop_event.is_set() and self.is_enabled:
                        if self._recalibrate_event.is_set():
                            self._recalibrate_event.clear()
                            base_energy = self._calibrate_threshold(recognizer, source, duration=min(0.4, self.ambient_adjust_s))
                            idle_timeouts = 0
                            print(f"[VOICE] Microphone recalibrated (threshold={base_energy:.0f}).")
                            continue

                        # Drain & discard live mic chunks during TTS playback + echo guard
                        # so stale speaker audio never triggers a false transcription afterward.
                        if self.speech_output.is_actively_speaking(self.echo_guard_s):
                            self.shared_state.set_voice_status("Speaking...")
                            stream = getattr(source, "stream", None)
                            if stream is not None:
                                try:
                                    stream.read(source.CHUNK)
                                except Exception:
                                    time.sleep(0.05)
                            else:
                                time.sleep(0.05)
                            continue

                        self.shared_state.set_voice_status("Listening...")
                        try:
                            audio = recognizer.listen(
                                source,
                                timeout=self.listen_timeout_s,
                                phrase_time_limit=self.phrase_time_limit_s,
                            )
                        except sr.WaitTimeoutError:
                            idle_timeouts += 1
                            if idle_timeouts >= 6:
                                idle_timeouts = 0
                                base_energy = self._calibrate_threshold(recognizer, source, duration=0.25)
                            continue

                        idle_timeouts = 0
                        if self._stop_event.is_set() or not self.is_enabled:
                            break
                        if self.speech_output.is_actively_speaking(0.05):
                            continue

                        self._enqueue_audio(audio)
            except Exception as exc:
                consecutive_errors += 1
                self.available = False
                if opened_once and consecutive_errors <= 3 and not self._stop_event.is_set():
                    self.shared_state.set_voice_status("Reconnecting mic...")
                    print(f"[WARNING] Microphone glitch ({exc}); retrying ({consecutive_errors}/3)...")
                    time.sleep(0.8)
                    continue
                self._mic_failed = True
                self.shared_state.set_voice_status(f"Mic unavailable ({type(exc).__name__})")
                print(f"[WARNING] Microphone unavailable: {exc}")
                return

            if not self.is_enabled and not self._stop_event.is_set():
                self.shared_state.set_voice_status("Muted (Press V)")

    def _process_audio(self, recognizer, audio) -> None:
        assert sr is not None
        self.shared_state.set_voice_status("Recognizing...")
        try:
            raw_resp = recognizer.recognize_google(audio, language=self.language, show_all=True)
            classes = self.detector.classes if self.detector is not None else ["pen"]
            transcript = select_best_transcript(raw_resp, known_classes=classes)
            if not transcript:
                return
        except TypeError:
            # Fallback if a mock/alternate recognizer does not accept show_all=True.
            try:
                transcript = recognizer.recognize_google(audio, language=self.language)
            except sr.UnknownValueError:
                return
        except sr.UnknownValueError:
            return
        except sr.RequestError as exc:
            self.shared_state.set_voice_status("STT offline / API error")
            print(f"[WARNING] Google Speech Recognition unavailable: {exc}")
            time.sleep(1.5)
            return
        except Exception as exc:
            self.shared_state.set_voice_status(f"STT error: {type(exc).__name__}")
            print(f"[WARNING] Speech recognition error: {exc}")
            time.sleep(1.0)
            return

        if transcript:
            self._handle_transcript(transcript)

    def process_query(
        self,
        transcript: str,
        *,
        speak: bool = True,
        force_speak: bool = False,
        log_prefix: str = "VOICE",
    ) -> Tuple[ParsedIntent, str]:
        """Parse a text query/command against live detections and optionally speak the answer."""
        with self._query_lock:
            classes = self.detector.classes if self.detector is not None else ["pen"]
            intent = parse_intent(
                transcript,
                known_classes=classes,
                gemini_fallback=self.enable_gemini_fallback,
                gemini_model=self.gemini_model,
            )
            if intent.kind == "clear_focus":
                self.shared_state.clear_focus()
            elif intent.kind == "set_focus":
                new_focus = FocusTarget(color=intent.target_color, label=intent.target_object)
                if new_focus.is_active:
                    self.shared_state.set_focus(new_focus)
            elif intent.kind == "calibrate":
                self.request_recalibrate()

            assessment, _ = self.shared_state.get_assessment()
            prev_answer = self.shared_state.snapshot_ui().get("last_answer", "")
            answer = answer_intent(intent, assessment, detector=self.detector, last_answer=prev_answer)

            print(f"[{log_prefix} Q] {transcript}")
            print(f"[{log_prefix} A] {answer}")

            self.shared_state.record_exchange(transcript, answer)
            if speak:
                signature = assessment.state_fingerprint() if assessment is not None else None
                always_speak = force_speak or intent.kind in {
                    "exit",
                    "help",
                    "repeat",
                    "calibrate",
                    "set_focus",
                    "clear_focus",
                    "list_colors",
                }
                spoken = self.speech_output.speak(
                    answer,
                    state_signature=signature,
                    question=intent.raw_text.lower(),
                    force=always_speak,
                )
                if not spoken:
                    print(f"[{log_prefix}] (Repeat answer suppressed because scene has not changed)")

            if intent.kind == "exit":
                self.shared_state.request_exit()

            return intent, answer

    def _handle_transcript(self, transcript: str) -> None:
        self.process_query(transcript, speak=True, force_speak=False, log_prefix="VOICE")

    def stop(self) -> None:
        """Stop the background voice capture and STT threads cleanly."""
        self._stop_event.set()
        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        if self._stt_thread is not None and self._stt_thread.is_alive():
            self._stt_thread.join(timeout=2.0)
        self._thread = None
        self._stt_thread = None
