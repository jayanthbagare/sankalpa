#!/usr/bin/env python3
"""Always-on local wake-word listener for Freefall.

Captures microphone audio from PipeWire (pw-record / parec), runs an adaptive
energy gate (<1% CPU when silent) followed by offline local faster-whisper
transcription, and dispatches spoken requests to Freefall when the wake keyword
(default: "Sankalpa") is heard.
"""

from __future__ import annotations

import argparse
import collections
import datetime
import io
import json
import math
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import unicodedata
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

RATE = 16000
FRAME_MS = 30
FRAME_SAMPLES = RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plat  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_DIR / "config" / "listener.toml"
FREEFALL_CLI = PROJECT_DIR / "bin" / "freefall-cli"
TRACK_CLI = PROJECT_DIR / "bin" / "sankalpa-track"
RUN_SCRIPT = PROJECT_DIR / "src" / "run_freefall.py"


def track_command() -> list[str]:
    """The tracker's command line (a shell script on Linux)."""
    if plat.IS_WINDOWS:
        return [sys.executable, str(PROJECT_DIR / "src" / "tracker.py")]
    return [str(TRACK_CLI)]
LISTENER_DIR = Path(__file__).resolve().parent

CANCEL_WORDS = {
    "cancel",
    "never mind",
    "nevermind",
    "stop",
    "abort",
    "dismiss",
    "nothing",
    "forget it",
}

FILLER_PREFIX = re.compile(
    r"^(?:(?:hey|ok|okay|oh|um|uh|yo|hi|hello|please)\s+)+",
    re.IGNORECASE,
)

QUESTION_START_RE = re.compile(
    r"^(?:"
    r"what|who|where|when|why|how|which|whose|"
    r"is|are|was|were|do|does|did|have|has|had|"
    r"can\s+you\s+(?:see|tell|read|explain|describe|summarize|check|answer|say|show|identify|confirm|find\s+out)|"
    r"could\s+you\s+(?:see|tell|read|explain|describe|summarize|check|answer|say|show|identify|confirm)|"
    r"tell\s+me|explain|describe|summarize|read\b|answer\b|say\b"
    r")\b",
    re.IGNORECASE,
)

ANSWER_ON_SCREEN_RE = re.compile(
    r"\b(?:answer|tell\s+me|write\b.*\bon\s+(?:the\s+)?screen|show\b.*\bon\s+(?:the\s+)?screen|display\b.*\bon\s+(?:the\s+)?screen)\b",
    re.IGNORECASE,
)


# A request to do something on the computer, however politely it is put:
# "open Firefox", "can you click the Save button?", "please scroll down".
ACTION_START_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+|just\s+)?|please\s+|just\s+)?"
    r"(?:open|launch|start|run|click|double[\s-]?click|right[\s-]?click|press|hit|tap|type|enter|"
    r"scroll|close|quit|exit|switch|go\s+(?:to|back|forward)|navigate|select|pick|choose|drag|move|"
    r"minimi[sz]e|maximi[sz]e|focus|copy|paste|cut|delete|remove|save|search|play|pause|resume|"
    r"create|make|new|send|reply|download|upload|refresh|reload|zoom|resize|toggle|turn|mute|unmute|"
    r"undo|redo|rename|drive)\b",
    re.IGNORECASE,
)


# A request to draw on the screen or show where something is: Guide mode,
# which draws on the overlay and touches nothing.
DRAW_REQUEST_RE = re.compile(
    r"^(?:(?:can|could|would|will)\s+you\s+(?:please\s+|just\s+)?|please\s+|just\s+)?"
    r"(?:draw|highlight|mark|circle|outline|underline|annotate|box|point\s+(?:to|at|out)|show\s+me)\b"
    r"|\bbounding\s+box\b|\bdraw\s+(?:a|an|the)\b",
    re.IGNORECASE,
)


@dataclass
class ListenerConfig:
    keyword: str = "sankalpa"
    keyword_meaning: str = "Conscious intention & resolve (सङ्कल्प)"
    aliases: list[str] = field(
        default_factory=lambda: [
            "sankalpa",
            "sankalp",
            "sankulpa",
            "sankalpaa",
            "sankhalpa",
            "sankalpha",
            "san kalpa",
            "sun kalpa",
            "sang kalpa",
            "son kalpa",
        ]
    )
    whisper_model: str = "base"
    language: str = "en"
    cpu_threads: int = 4
    freefall_mode: str = "dry-run"
    # Mode for spoken requests to do something ("open Firefox", "click Save").
    # "drive" uses the real pointer and keyboard; "dry-run" only plans.
    action_mode: str = "drive"
    launch_in_terminal: bool = True
    auto_guide_questions: bool = True
    toast_enabled: bool = True
    toast_duration_s: float = 6.0
    toast_opacity: float = 0.56
    armed_timeout_s: float = 12.0
    min_rms: float = 350.0
    speech_ratio: float = 2.6
    silence_ms: int = 900
    max_utterance_s: float = 15.0
    cooldown_s: float = 1.5
    play_chime: bool = True
    notify: bool = True


def load_config(path: Path = CONFIG_PATH) -> ListenerConfig:
    cfg = ListenerConfig()
    if not path.is_file():
        return cfg
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        log(f"warning: failed to parse {path}: {exc}; using defaults")
        return cfg
    for key, val in data.items():
        if hasattr(cfg, key):
            setattr(cfg, key, val)
    if cfg.keyword and cfg.keyword.lower() not in [a.lower() for a in cfg.aliases]:
        cfg.aliases = [cfg.keyword.lower(), *cfg.aliases]
    return cfg


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def record_listener_issue(source: str, request: str, error_msg: str, raw_transcript: str = "") -> None:
    """Record a failed/dropped voice wake into the last-5 requests log for debugging."""
    try:
        if str(LISTENER_DIR) not in sys.path:
            sys.path.insert(0, str(LISTENER_DIR))
        from run_freefall import save_request_record

        save_request_record(
            {
                "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
                "source": source,
                "raw_transcript": raw_transcript,
                "request": request,
                "mode": "listener",
                "headless": True,
                "duration_s": 0.0,
                "exit_code": 1,
                "session_id": "",
                "model": "",
                "toast_shown": False,
                "answers": [],
                "commands": [],
                "errors": [error_msg],
                "full_output": error_msg,
            }
        )
    except Exception as exc:
        log(f"warning: failed to log listener issue: {exc}")


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKD", text or "")
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"[^\w\s']", " ", s.lower())
    return " ".join(s.split())


def build_keyword_regex(cfg: ListenerConfig) -> re.Pattern[str]:
    terms = sorted(
        {normalize_text(t) for t in [cfg.keyword, *cfg.aliases] if normalize_text(t)},
        key=len,
        reverse=True,
    )
    pattern = "|".join(re.escape(t).replace(r"\ ", r"[\s\-]+") for t in terms)
    return re.compile(rf"\b(?:{pattern})\b", re.IGNORECASE)


def extract_wake_command(raw_text: str, kw_re: re.Pattern[str]) -> tuple[bool, str]:
    """Return (triggered, remaining_command).

    Strips repeated wake words (e.g. "Sankalpa, Sankalpa.") so calling the
    keyword multiple times cleanly arms the listener instead of dispatching
    the keyword itself as a task.
    """
    cleaned = (raw_text or "").strip()
    if not cleaned:
        return False, ""
    norm = normalize_text(cleaned)
    m = kw_re.search(norm)
    if not m:
        return False, ""

    raw_match = kw_re.search(cleaned)
    if raw_match:
        remainder = cleaned[raw_match.end() :]
    else:
        remainder = norm[m.end() :]

    # Repeatedly strip punctuation, filler words, and repeated wake keywords
    while True:
        prev = remainder
        remainder = re.sub(r"^[\s,.:;!\-–—?]+", "", remainder).strip()
        remainder = FILLER_PREFIX.sub("", remainder).strip()
        remainder = re.sub(r"^[\s,.:;!\-–—?]+", "", remainder).strip()
        again = kw_re.match(remainder)
        if again:
            remainder = remainder[again.end() :]
        if remainder == prev:
            break

    return True, remainder


def is_answer_request(text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    return "?" in s or bool(QUESTION_START_RE.search(s)) or bool(ANSWER_ON_SCREEN_RE.search(s))


def is_action_request(text: str) -> bool:
    return bool(ACTION_START_RE.search((text or "").strip()))


def route_mode(cfg: ListenerConfig, text: str) -> str:
    """The Freefall mode a spoken request runs in.

    A request to show an answer on screen, or a plain question, is answered in
    guide mode (a toast, nothing is touched). A request to act runs in
    `action_mode`, even when it is phrased as a question ("can you open ...?").
    Anything else runs in `freefall_mode`.
    """
    base = cfg.freefall_mode or "dry-run"
    if base == "guide":
        return "guide"
    if cfg.auto_guide_questions and ANSWER_ON_SCREEN_RE.search(text or ""):
        return "guide"
    if DRAW_REQUEST_RE.search((text or "").strip()):
        return "guide"
    if is_action_request(text):
        return cfg.action_mode or base
    if cfg.auto_guide_questions and is_answer_request(text):
        return "guide"
    return base


def notify(cfg: ListenerConfig, title: str, body: str = "", urgency: str = "normal") -> None:
    if not cfg.notify:
        return
    if plat.IS_WINDOWS:
        try:
            cmd = [*plat.win_script("toast.py"), "--title", title, "--duration", "3.5", body or " "]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception as exc:
            log(f"toast failed: {exc}")
        return
    try:
        if shutil.which("omarchy-notification-send"):
            cmd = ["omarchy-notification-send", "-u", urgency, "-t", "3500", title]
            if body:
                cmd.append(body)
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        elif shutil.which("notify-send"):
            cmd = ["notify-send", "-a", "Freefall", "-u", urgency, "-t", "3500", title, body]
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        log(f"notify error: {exc}")


def synthesize_chime_wav(freq1: float = 528.0, freq2: float = 792.0, duration_s: float = 0.24) -> bytes:
    """Generate a gentle harmonic chime (528 Hz + fifth) as 16-bit mono WAV."""
    sr = 24000
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    env = np.minimum(1.0, t / 0.015) * np.exp(-t * 11.0)
    sig = 0.20 * (0.7 * np.sin(2.0 * math.pi * freq1 * t) + 0.3 * np.sin(2.0 * math.pi * freq2 * t)) * env
    pcm = np.clip(sig * 32767.0, -32768, 32767).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)
    return buf.getvalue()


def play_chime(cfg: ListenerConfig, *, ready: bool = True) -> None:
    if not cfg.play_chime:
        return
    wav_bytes = synthesize_chime_wav(528.0, 792.0, 0.24) if ready else synthesize_chime_wav(660.0, 990.0, 0.20)

    def _play() -> None:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(prefix="freefall-chime-", suffix=".wav", delete=False) as tf:
                tf.write(wav_bytes)
                tmp_path = tf.name
            if plat.IS_WINDOWS:
                import winsound

                winsound.PlaySound(tmp_path, winsound.SND_FILENAME)
            elif shutil.which("pw-play"):
                subprocess.run(["pw-play", tmp_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            elif shutil.which("paplay"):
                subprocess.run(["paplay", tmp_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
            elif shutil.which("aplay"):
                subprocess.run(["aplay", "-q", tmp_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3)
        except Exception:
            pass
        finally:
            if tmp_path:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

    threading.Thread(target=_play, daemon=True).start()


def dispatch_tracking(cfg: ListenerConfig, task_text: str) -> bool:
    """"Track the pen" / "stop tracking": the local tracker (src/tracker.py)
    answers these in well under a second; no model in the cloud is asked.
    True when the request was one of them."""
    try:
        import tracker
    except Exception as exc:
        log(f"tracker unavailable: {exc}")
        return False
    parsed = tracker.parse_request(task_text)
    if parsed is None:
        return False
    kind, names = parsed
    kw_title = cfg.keyword.capitalize()
    t0 = time.monotonic()
    args = ["--stop"] if kind == "stop" else names
    try:
        out = subprocess.run([*track_command(), *args], capture_output=True, text=True, timeout=240, **plat.hidden())
        reply = json.loads(out.stdout.strip().splitlines()[-1]) if out.stdout.strip() else {}
    except Exception as exc:
        reply = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    took = time.monotonic() - t0
    log(f"tracker {kind} {names} -> {reply} ({took:.2f}s)")
    if not reply.get("ok"):
        notify(cfg, f"{kw_title} · Tracking failed", str(reply.get("error", "see state/tracker.log")), "critical")
    elif kind == "stop":
        notify(cfg, f"{kw_title} · Tracking stopped")
    else:
        notify(cfg, f"{kw_title} · Tracking {', '.join(names)}", 'Say "stop tracking" to end')
    play_chime(cfg, ready=False)
    return True


def dispatch_freefall(
    cfg: ListenerConfig,
    task_text: str,
    *,
    source: str = "voice",
    raw_transcript: str = "",
) -> None:
    kw_title = cfg.keyword.capitalize()
    if dispatch_tracking(cfg, task_text):
        return
    mode = route_mode(cfg, task_text)
    as_guide_toast = mode == "guide"
    # Drive runs without a terminal too: a window opening over the screen
    # would cover what Sankalpa is about to click, and take the focus.
    headless = as_guide_toast or mode == "drive"

    log(f"dispatching to Freefall (mode={mode}, headless={headless}): {task_text!r}")
    if as_guide_toast:
        title = f"{kw_title} · Thinking..."
    elif mode == "drive":
        title = f"{kw_title} · Acting (touch the mouse to stop)"
    else:
        title = f"Freefall ({kw_title})"
    notify(cfg, title, task_text)
    play_chime(cfg, ready=False)

    cli = str(FREEFALL_CLI)
    env = os.environ.copy()
    env["SANKALPA_SOURCE"] = source
    env["SANKALPA_RAW_TRANSCRIPT"] = raw_transcript

    if plat.IS_WINDOWS:
        # No terminal window on Windows: every request runs headless, and
        # the answer comes as a toast.
        env["SANKALPA_HEADLESS"] = "1"
        cmd = [sys.executable, str(RUN_SCRIPT), "--mode", mode, "--text", task_text]
    elif headless or not cfg.launch_in_terminal or not shutil.which("omarchy-launch-tui"):
        cmd = [cli, "--source", source, "--raw", raw_transcript, "--headless", "--mode", mode, task_text]
    else:
        cmd = [
            "omarchy-launch-tui",
            "--app-id=TUI.float",
            f"--title=Freefall — {kw_title}",
            cli,
            "--source",
            source,
            "--raw",
            raw_transcript,
            "--run",
            "--mode",
            mode,
            task_text,
        ]

    try:
        subprocess.Popen(cmd, env=env, **plat.detached(), **({"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL} if plat.IS_WINDOWS else {}))
    except Exception as exc:
        log(f"failed to launch Freefall: {exc}")
        notify(cfg, "Freefall launch failed", str(exc), urgency="critical")
        record_listener_issue(source, task_text, f"Failed to launch Freefall: {exc}", raw_transcript=raw_transcript)


def open_mic_stream() -> subprocess.Popen[bytes]:
    if plat.IS_WINDOWS:
        sys.path.insert(0, str(plat.WIN_DIR))
        import mic

        log("starting microphone stream: the default input device (sounddevice)")
        return mic.MicStream(RATE, FRAME_SAMPLES)  # type: ignore[return-value]
    if shutil.which("pw-record"):
        cmd = [
            "pw-record",
            "--raw",
            "--format",
            "s16",
            "--rate",
            str(RATE),
            "--channels",
            "1",
            "--latency",
            "50ms",
            "-",
        ]
    elif shutil.which("parec"):
        cmd = [
            "parec",
            "--format=s16le",
            f"--rate={RATE}",
            "--channels=1",
            "--latency-msec=50",
        ]
    else:
        raise RuntimeError("Neither pw-record nor parec found on PATH")
    log(f"starting microphone stream: {' '.join(shlex.quote(c) for c in cmd)}")
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = stream.read(n - len(buf))
        if not part:
            return b""
        buf.extend(part)
    return bytes(buf)


class WakeListener:
    def __init__(self, cfg: ListenerConfig):
        self.cfg = cfg
        self.kw_re = build_keyword_regex(cfg)
        self.stop_event = threading.Event()
        self.reload_event = threading.Event()
        self.proc: subprocess.Popen[bytes] | None = None
        self.model = None
        self.state_lock = threading.Lock()
        self.armed_until: float = 0.0
        self.armed_announced_expired: bool = True
        self.cooldown_until: float = 0.0
        self.ignore_mic_until: float = 0.0
        self.work_q: queue.Queue[tuple[bytes, bool] | None] = queue.Queue(maxsize=4)

    def load_model(self) -> None:
        from faster_whisper import WhisperModel

        t0 = time.perf_counter()
        log(f"loading faster-whisper model={self.cfg.whisper_model!r} (int8, threads={self.cfg.cpu_threads})...")
        self.model = WhisperModel(
            self.cfg.whisper_model,
            device="cpu",
            compute_type="int8",
            cpu_threads=self.cfg.cpu_threads,
        )
        log(f"model ready in {time.perf_counter() - t0:.2f}s — listening for keyword {self.cfg.keyword.capitalize()!r}")

    def reload_config(self) -> None:
        old_model = self.cfg.whisper_model
        self.cfg = load_config()
        self.kw_re = build_keyword_regex(self.cfg)
        if self.cfg.whisper_model != old_model:
            self.load_model()
        log(f"reloaded config: keyword={self.cfg.keyword!r}, mode={self.cfg.freefall_mode!r}")

    def is_armed(self) -> bool:
        with self.state_lock:
            return time.monotonic() < self.armed_until

    def arm(self) -> None:
        now = time.monotonic()
        with self.state_lock:
            self.armed_until = now + self.cfg.armed_timeout_s
            self.armed_announced_expired = False
            # Ignore the laptop speaker's own 240ms chime so it never triggers a fake utterance
            if self.cfg.play_chime:
                self.ignore_mic_until = now + 0.38

    def disarm(self, *, cooldown: bool = False) -> None:
        now = time.monotonic()
        with self.state_lock:
            self.armed_until = 0.0
            self.armed_announced_expired = True
            if cooldown:
                self.cooldown_until = now + self.cfg.cooldown_s
                if self.cfg.play_chime:
                    self.ignore_mic_until = now + 0.35

    def transcribe(self, pcm_bytes: bytes, *, was_armed: bool = False) -> str:
        audio = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        if len(audio) < RATE // 4:
            return ""
        kw = self.cfg.keyword.capitalize()
        prompt = f"{kw}. Hey {kw}. Open, click, search, scroll, type, close, show, answer."
        segments, _info = self.model.transcribe(
            audio,
            language=self.cfg.language or None,
            beam_size=1,
            best_of=1,
            temperature=0.0,
            condition_on_previous_text=False,
            no_speech_threshold=0.75 if was_armed else 0.6,
            vad_filter=not was_armed,
            vad_parameters={"min_silence_duration_ms": 300, "speech_pad_ms": 150},
            initial_prompt=prompt,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()

    def handle_utterance(self, pcm_bytes: bytes, *, was_armed: bool = False) -> None:
        now = time.monotonic()
        with self.state_lock:
            in_cooldown = now < self.cooldown_until
            still_armed = now < self.armed_until
        if in_cooldown and not was_armed:
            return

        armed = was_armed or still_armed
        dur_s = len(pcm_bytes) / (RATE * 2)

        t0 = time.perf_counter()
        try:
            text = self.transcribe(pcm_bytes, was_armed=armed)
        except Exception as exc:
            log(f"transcription error: {exc}")
            if armed:
                record_listener_issue("voice-armed", "(transcription error)", f"Whisper error: {exc}")
            return
        elapsed_ms = (time.perf_counter() - t0) * 1000

        if not text:
            if armed:
                log(f"armed utterance ({dur_s:.1f}s audio, {elapsed_ms:.0f}ms) transcribed empty; still listening")
            return

        triggered, command = extract_wake_command(text, self.kw_re)

        if triggered:
            log(f"heard wake ({elapsed_ms:.0f}ms): {text!r}")
            if command:
                self.disarm(cooldown=True)
                dispatch_freefall(self.cfg, command, source="voice-single", raw_transcript=text)
            else:
                self.arm()
                kw = self.cfg.keyword.capitalize()
                log(f"{kw} armed for {self.cfg.armed_timeout_s:.0f}s — awaiting command")
                play_chime(self.cfg, ready=True)
                notify(self.cfg, f"{kw} — Listening...", "Speak your request for Freefall")
            return

        if armed:
            norm = normalize_text(text)
            if norm in CANCEL_WORDS:
                self.disarm(cooldown=False)
                log(f"disarmed by cancel word: {text!r}")
                notify(self.cfg, f"{self.cfg.keyword.capitalize()} cancelled")
                return
            self.disarm(cooldown=True)
            log(f"heard armed command ({elapsed_ms:.0f}ms): {text!r}")
            dispatch_freefall(self.cfg, text, source="voice-armed", raw_transcript=text)

    def _worker_loop(self) -> None:
        while not self.stop_event.is_set():
            try:
                item = self.work_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                return
            pcm, was_armed = item
            try:
                self.handle_utterance(pcm, was_armed=was_armed)
            except Exception as exc:
                log(f"worker error: {exc}")

    def stop(self) -> None:
        self.stop_event.set()
        try:
            self.work_q.put_nowait(None)
        except queue.Full:
            pass
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.terminate()
            except Exception:
                pass

    def run(self) -> int:
        self.load_model()
        worker = threading.Thread(target=self._worker_loop, name="whisper-worker", daemon=True)
        worker.start()

        notify(
            self.cfg,
            f"Freefall listening for “{self.cfg.keyword.capitalize()}”",
            self.cfg.keyword_meaning,
        )

        while not self.stop_event.is_set():
            try:
                self.proc = open_mic_stream()
            except Exception as exc:
                log(f"mic stream failed: {exc}; retrying in 3s")
                self.stop_event.wait(3.0)
                continue

            self._read_loop(self.proc)

            if self.proc.poll() is None:
                self.proc.terminate()
                try:
                    self.proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
            self.proc = None

            if not self.stop_event.is_set():
                log("microphone stream ended; reconnecting in 2s...")
                self.stop_event.wait(2.0)

        log("listener stopped cleanly")
        return 0

    def _read_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stdout = proc.stdout
        if stdout is None:
            return

        pre_roll = collections.deque(maxlen=16)  # 480 ms pre-roll
        noise_floor = 120.0
        in_speech = False
        started_armed = False
        onset_count = 0
        silence_frames = 0
        speech_buf = bytearray()

        while not self.stop_event.is_set():
            if self.reload_event.is_set():
                self.reload_event.clear()
                self.reload_config()

            chunk = read_exact(stdout, FRAME_BYTES)
            if not chunk:
                err = proc.stderr.read().decode("utf-8", "replace").strip() if proc.stderr else ""
                if err:
                    log(f"mic stream stderr: {err}")
                return

            now = time.monotonic()
            with self.state_lock:
                ignoring = now < self.ignore_mic_until
                armed_now = now < self.armed_until
                expired = (not armed_now) and (not self.armed_announced_expired) and (not in_speech)
                if expired:
                    self.armed_announced_expired = True

            if expired:
                kw = self.cfg.keyword.capitalize()
                log(f"{kw} armed window expired (no command heard)")
                notify(self.cfg, f"{kw} timed out", "No spoken command heard after wake word")
                record_listener_issue(
                    "voice-armed",
                    "(no command heard)",
                    f"{kw} armed window expired after {self.cfg.armed_timeout_s:.0f}s with no spoken command detected above mic threshold (noise_floor={noise_floor:.0f}, min_rms={self.cfg.min_rms:.0f})",
                )

            if ignoring:
                # Discard chime playback frames so the mic never triggers on our own chime
                pre_roll.clear()
                onset_count = 0
                continue

            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32)
            rms = float(np.sqrt(np.mean(samples * samples)))

            # Slightly more sensitive while actively armed for a command
            min_rms = self.cfg.min_rms * (0.72 if armed_now else 1.0)
            ratio = self.cfg.speech_ratio * (0.85 if armed_now else 1.0)
            threshold = max(min_rms, noise_floor * ratio)
            onset_needed = 3 if armed_now else 4
            silence_limit = max(1, self.cfg.silence_ms // FRAME_MS)
            max_frames = max(10, int(self.cfg.max_utterance_s * 1000 // FRAME_MS))

            if not in_speech:
                pre_roll.append(chunk)
                if rms >= threshold:
                    onset_count += 1
                    if onset_count >= onset_needed:
                        in_speech = True
                        started_armed = armed_now
                        silence_frames = 0
                        speech_buf.clear()
                        for f in pre_roll:
                            speech_buf.extend(f)
                        pre_roll.clear()
                else:
                    onset_count = 0
                    noise_floor = 0.96 * noise_floor + 0.04 * min(rms, threshold)
            else:
                speech_buf.extend(chunk)
                if rms < threshold * 0.72:
                    silence_frames += 1
                else:
                    silence_frames = 0

                n_frames = len(speech_buf) // FRAME_BYTES
                if silence_frames >= silence_limit or n_frames >= max_frames:
                    pcm = bytes(speech_buf)
                    speech_buf.clear()
                    was_armed = started_armed
                    in_speech = False
                    started_armed = False
                    onset_count = 0
                    silence_frames = 0
                    try:
                        self.work_q.put_nowait((pcm, was_armed))
                    except queue.Full:
                        log("warning: transcription queue full; dropping oldest utterance")
                        try:
                            self.work_q.get_nowait()
                        except queue.Empty:
                            pass
                        self.work_q.put_nowait((pcm, was_armed))


def main() -> int:
    parser = argparse.ArgumentParser(description="Freefall wake-word listener")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--test-match", metavar="TEXT", help="Test keyword matching on a phrase and exit")
    parser.add_argument("--test-route", metavar="TEXT", help="Print the mode a spoken request would run in and exit")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.test_route is not None:
        import tracker

        parsed = tracker.parse_request(args.test_route)
        print(f"track {parsed}" if parsed else route_mode(cfg, args.test_route))
        return 0
    if args.test_match is not None:
        kw_re = build_keyword_regex(cfg)
        triggered, cmd = extract_wake_command(args.test_match, kw_re)
        print(f"keyword={cfg.keyword!r} triggered={triggered} command={cmd!r}")
        return 0 if triggered else 1

    # Load the tracker's models now, so the first "track ..." is fast.
    if (PROJECT_DIR / ".venv-track").is_dir():
        subprocess.Popen(
            [*track_command(), "--warm"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **plat.hidden()
        )
    listener = WakeListener(cfg)
    signal.signal(signal.SIGTERM, lambda *_: listener.stop())
    signal.signal(signal.SIGINT, lambda *_: listener.stop())
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, lambda *_: listener.reload_event.set())
    return listener.run()


if __name__ == "__main__":
    sys.exit(main())
