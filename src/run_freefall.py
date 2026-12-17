#!/usr/bin/env python3
"""Run Freefall client against the local brain with automatic full-screen share.

1. Ensures the local Freefall brain is listening on 127.0.0.1:8765 (starting it
   for this run if not already running).
2. Arms the one-shot /run/user/<uid>/freefall-autoshare sentinel so
   freefall-share-picker grants the full focused monitor with no popup.
3. Proxies the WebSocket over an ephemeral loopback port with a brief 0.7s
   initial handshake delay so Hyprland/PipeWire delivers the first full-screen
   frame before freefall-linux grabs it.
4. Captures any `say:` answers from Freefall and overlays them as a large
   translucent Wayland toast via `sankalpa-toast`.
5. Records a complete debug log of the last 5 Sankalpa / Freefall requests to:
   - ~/.local/state/freefall/recent-requests.json
   - ~/.local/state/freefall/recent-requests.log
"""

from __future__ import annotations

import asyncio
import datetime
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import plat  # noqa: E402

PROJECT_DIR = Path(__file__).resolve().parent.parent
FREEFALL_BIN = str(Path.home() / ".local" / "bin" / "freefall")
# The Sankalpa fork of Freefall's Linux client (branch sankalpa-drive): drive
# mode with Hyprland's virtual pointer and keyboard, and user takeover.
FORK_CLIENT = (
    PROJECT_DIR
    / "freefall"
    / "clients"
    / "target"
    / "release"
    / ("freefall-windows.exe" if plat.IS_WINDOWS else "freefall-linux")
)
# The fork's brain (Freefall 0.3 plus Sankalpa's fixes), installed from
# freefall/ into its own virtualenv: uv pip install --python freefall/.venv/bin/python -e freefall
FORK_BRAIN_PYTHON = plat.venv_python(PROJECT_DIR / "freefall" / ".venv")
# Drive tasks take several model turns; the client's default is 30 seconds.
DRIVE_SECONDS = "180"
GUIDE_SECONDS = "75"
# What the model has to know about this desktop to act on it.
WINDOWS_DRIVE_HINT = (
    "\n\n(About this computer: Windows. "
    'To open an app, a folder or a web page, write open "Name" (open "Notepad", open "Downloads", '
    'open "https://example.com"); it needs no keys. If open reports open_not_found, press the win key, type the '
    "name and press Return. "
    'A web page: open "https://..." puts it in a new tab of the browser, which is all that "open X in a tab" needs; '
    "do not type addresses yourself. "
    "Keys and typed text go to the focused window, and that is often NOT the window you mean: before any key or text, "
    "click once inside the window it is for (a click focuses the window).{focus})"
)
DRIVE_HINT = (
    "\n\n(About this computer: Linux with the Hyprland window manager, Omarchy. "
    'To open an app, a home folder or a web page, write open "Name" (open "Firefox", open "Downloads", '
    'open "https://example.com"); it needs no keys. If open reports open_not_found, press super+space for the '
    "app launcher, type the name and press Return. Pressing super alone does nothing here. "
    "Windows are tiled; there is no taskbar and there are no desktop icons. "
    'A web page: open "https://..." puts it in a new tab of the browser, which is all that "open X in a tab" needs; '
    "do not type addresses yourself. "
    "Keys and typed text go to the focused window, and that is often NOT the window you mean: before any key or text, "
    "click once inside the window it is for (a click focuses the window).{focus})"
)


def focus_note() -> str:
    """Which window has the keyboard as the run starts, for the model."""
    if plat.IS_WINDOWS:
        title = plat.foreground_window().replace('"', "")[:60]
        return f' Right now the keyboard is in the window titled "{title}".' if title else ""
    try:
        out = subprocess.run(["hyprctl", "activewindow", "-j"], capture_output=True, text=True, timeout=2).stdout
        w = json.loads(out)
        name = str(w.get("class") or "").replace('"', "")[:40]
        if not name:
            return ""
        x, y = w["at"]
        return f" Right now the keyboard is in the {name} window at the {'left' if x < 1000 else 'right'} of the screen."
    except Exception:
        return ""
# Freefall's safety check asks before some actions; this dialog puts the
# question to the user (Enter allows, Esc denies).
CONFIRM_BIN = PROJECT_DIR / "bin" / "sankalpa-confirm"
# Where the model's drawings (a box around something, an arrow, a labelled
# point) show: a click-through overlay on top of the screen.
OVERLAY_BIN = PROJECT_DIR / "bin" / "sankalpa-overlay"
# Guide answers in words unless told that it can draw here.
GUIDE_HINT = (
    "\n\n(You can draw on this screen and the user sees it at once. When asked to draw, box, mark, outline, "
    "circle, highlight or show where something is, you must draw it: a bounding box is highlight X Y W H with "
    "the top-left corner and the size in screenshot pixels, tight around the thing itself. Do not also put a "
    "point on something you boxed: it covers it. Never say you drew "
    "something without a highlight, circle, arrow or point line. If the thing is not visible, say so and draw nothing. You cannot follow a moving thing yourself, but this computer can: if asked to track or follow something, box it once and tell the user to say \"Sankalpa, track the <thing>\" for a box that follows it.)"
)
TOAST_BIN = PROJECT_DIR / "bin" / "sankalpa-toast"
CONFIG_PATH = PROJECT_DIR / "config" / "listener.toml"
STATE_DIR = PROJECT_DIR / "state"
HISTORY_JSON = STATE_DIR / "recent-requests.json"
HISTORY_LOG = STATE_DIR / "recent-requests.log"
MAX_HISTORY = 5
MAX_OUTPUT_CHARS = 16000

BRAIN_HOST = "127.0.0.1"
BRAIN_PORT = 8765
FIRST_FRAME_WARMUP_S = 0.7

SESSION_RE = re.compile(r"\bsession\s+(s_[0-9a-f]+)\b")
PROVIDER_RE = re.compile(r"\(provider=([^\s)]+)")


def port_open(host: str, port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(0.3)
        return s.connect_ex((host, port)) == 0


def sentinel_path() -> Path:
    if plat.IS_WINDOWS:  # Windows asks nothing before sharing: the file is unused
        return Path(os.environ.get("TEMP", ".")) / "freefall-autoshare"
    runtime = os.environ.get("XDG_RUNTIME_DIR") or f"/run/user/{os.getuid()}"
    return Path(runtime) / "freefall-autoshare"


def load_toast_settings() -> tuple[bool, str, float, float]:
    enabled, keyword, duration, opacity = True, "Sankalpa", 6.0, 0.56
    if CONFIG_PATH.is_file():
        try:
            data = tomllib.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            enabled = bool(data.get("toast_enabled", enabled))
            keyword = str(data.get("keyword", keyword)).capitalize()
            duration = float(data.get("toast_duration_s", duration))
            opacity = float(data.get("toast_opacity", opacity))
        except Exception:
            pass
    return enabled, keyword, duration, opacity


def show_toast(answer: str) -> bool:
    text = answer.strip()
    if not text or not (plat.IS_WINDOWS or TOAST_BIN.is_file()):
        return False
    enabled, title, duration, opacity = load_toast_settings()
    if not enabled:
        return False
    try:
        subprocess.Popen(
            [
                *(plat.win_script("toast.py") if plat.IS_WINDOWS else [str(TOAST_BIN)]),
                "--title",
                title,
                "--duration",
                str(duration),
                "--opacity",
                str(opacity),
                text,
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            **plat.detached(),
        )
        return True
    except Exception as exc:
        print(f"warning: failed to launch sankalpa-toast: {exc}", file=sys.stderr, flush=True)
        return False


def parse_cli_meta(argv: list[str]) -> tuple[str, str]:
    mode, text = "dry-run", ""
    i = 0
    while i < len(argv):
        if argv[i] == "--mode" and i + 1 < len(argv):
            mode = argv[i + 1]
            i += 2
        elif argv[i] == "--text" and i + 1 < len(argv):
            text = argv[i + 1]
            i += 2
        else:
            i += 1
    return mode, text


def client_command(mode: str, argv: list[str], brain_url: str) -> list[str]:
    """The Freefall client for this run. Drive mode (the real pointer and
    keyboard) exists only in the fork; SANKALPA_CLIENT=fork uses it for every
    mode. The fork asks before the first frame unless told --yes; the user
    asked for this run, so it is."""
    # Guide draws on screen, and only the fork has the overlay hook.
    # On Windows the fork's client is the only one Sankalpa uses.
    wants_fork = plat.IS_WINDOWS or mode in ("drive", "guide") or os.environ.get("SANKALPA_CLIENT") == "fork"
    if not wants_fork or (mode == "guide" and not FORK_CLIENT.is_file()):
        return [FREEFALL_BIN, "client", "--brain", brain_url, *argv]
    if not FORK_CLIENT.is_file():
        build = (
            "cargo build --release -p freefall-windows"
            if plat.IS_WINDOWS
            else "cargo build --release --features pipewire -p freefall-linux"
        )
        raise FileNotFoundError(f"the client is not built: {FORK_CLIENT} ({build} in freefall/clients)")
    args = list(argv)
    extra = ["--yes"]
    if plat.IS_WINDOWS:
        # A script needs its interpreter: the hook takes a JSON list.
        extra += ["--draw-command", json.dumps(plat.win_script("overlay.py"))]
    elif OVERLAY_BIN.is_file():
        extra += ["--draw-command", str(OVERLAY_BIN)]
    if mode == "guide" and "--text" in args and args.index("--text") + 1 < len(args):
        i = args.index("--text") + 1
        args[i] = args[i] + GUIDE_HINT
        # Looking closer (inspect) and then drawing takes two model turns.
        extra += ["--seconds", GUIDE_SECONDS]
    if mode == "drive":
        # The brain asks before every Space, Return and typed text, because a
        # full-screen client cannot tell it which field has the focus. That
        # one question is answered yes; a send, a delete, a payment or
        # anything it scores as risky still shows the Allow / Deny dialog.
        extra += ["--allow-drive", "--approve-unknown-focus", "--seconds", DRIVE_SECONDS]
        if plat.IS_WINDOWS:
            extra += ["--confirm-command", json.dumps(plat.win_script("confirm.py"))]
        elif CONFIRM_BIN.is_file():
            extra += ["--confirm-command", str(CONFIRM_BIN)]
        if "--text" in args and args.index("--text") + 1 < len(args):
            i = args.index("--text") + 1
            hint = WINDOWS_DRIVE_HINT if plat.IS_WINDOWS else DRIVE_HINT
            args[i] = args[i] + hint.replace("{focus}", focus_note())
    return [str(FORK_CLIENT), "--brain", brain_url, *extra, *args]


def brain_command() -> list[str]:
    """The brain for this run: the fork's when it is installed, else the one
    in the Freefall AppImage."""
    if FORK_BRAIN_PYTHON.is_file() and os.environ.get("SANKALPA_BRAIN") != "appimage":
        start = 'import sys; from freefall.cli import main; sys.argv[0] = "freefall-brain"; sys.exit(main())'
        return [str(FORK_BRAIN_PYTHON), "-c", start, "serve", "--host", BRAIN_HOST]
    return [FREEFALL_BIN, "brain"]


def format_history_log(entries: list[dict]) -> str:
    if not entries:
        return "No Sankalpa requests recorded yet.\n"
    blocks: list[str] = []
    for idx, e in enumerate(entries, 1):
        status = e.get("status", "done")
        lines = [
            "========================================================================",
            f"#{idx}  {e.get('timestamp', '?')}  |  status={status}  |  source={e.get('source', '?')}  |  mode={e.get('mode', '?')}  |  exit={e.get('exit_code', '?')}  |  {e.get('duration_s', 0):.2f}s",
            f"Request:        {e.get('request', '')}",
        ]
        if e.get("raw_transcript"):
            lines.append(f"Heard (raw):    {e['raw_transcript']}")
        if e.get("model"):
            lines.append(f"Model:          {e['model']}")
        if e.get("session_id"):
            lines.append(f"Session:        {e['session_id']}")
        lines.append(f"Toast shown:    {e.get('toast_shown', False)}")
        if e.get("answers"):
            lines.append("Answers (say):")
            for a in e["answers"]:
                lines.append(f"  - {a}")
        if e.get("commands"):
            lines.append("Commands:")
            for c in e["commands"]:
                lines.append(f"  - {c}")
        if e.get("errors"):
            lines.append("Errors:")
            for err in e["errors"]:
                lines.append(f"  - {err}")
        full_out = (e.get("full_output") or "").rstrip()
        if full_out:
            lines.append("--- Full Output ---")
            lines.append(full_out)
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def save_request_record(record: dict) -> None:
    try:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        existing: list[dict] = []
        if HISTORY_JSON.is_file():
            try:
                loaded = json.loads(HISTORY_JSON.read_text(encoding="utf-8"))
                if isinstance(loaded, list):
                    existing = loaded
            except Exception:
                existing = []
        run_id = record.get("run_id")
        if run_id:
            existing = [e for e in existing if e.get("run_id") != run_id]
        updated = [record, *existing][:MAX_HISTORY]

        tmp_json = HISTORY_JSON.with_suffix(".json.tmp")
        tmp_json.write_text(json.dumps(updated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp_json.replace(HISTORY_JSON)

        tmp_log = HISTORY_LOG.with_suffix(".log.tmp")
        tmp_log.write_text(format_history_log(updated), encoding="utf-8")
        tmp_log.replace(HISTORY_LOG)
    except Exception as exc:
        print(f"warning: failed to write request history: {exc}", file=sys.stderr, flush=True)


async def run(argv: list[str]) -> int:
    started_at = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    run_id = f"{int(time.time() * 1000)}-{os.getpid()}"
    t0 = time.perf_counter()
    mode, request_text = parse_cli_meta(argv)

    brain_proc: asyncio.subprocess.Process | None = None
    brain_reader_task: asyncio.Task | None = None
    sentinel = sentinel_path()

    all_output: list[str] = []
    said_lines: list[str] = []
    commands: list[str] = []
    errors: list[str] = []
    session_id = ""
    model_name = ""
    toast_shown = False
    exit_code: int | None = None
    status = "running"

    def flush_record(cur_status: str | None = None) -> None:
        full_text = "".join(all_output)
        if len(full_text) > MAX_OUTPUT_CHARS:
            full_text = full_text[:MAX_OUTPUT_CHARS] + "\n... [truncated]"
        save_request_record(
            {
                "run_id": run_id,
                "status": cur_status or status,
                "timestamp": started_at,
                "source": os.environ.get("SANKALPA_SOURCE") or "cli",
                "raw_transcript": os.environ.get("SANKALPA_RAW_TRANSCRIPT") or "",
                "request": request_text,
                "mode": mode,
                "headless": os.environ.get("SANKALPA_HEADLESS") == "1",
                "duration_s": round(time.perf_counter() - t0, 2),
                "exit_code": exit_code,
                "session_id": session_id,
                "model": model_name,
                "toast_shown": toast_shown,
                "answers": list(said_lines),
                "commands": list(commands),
                "errors": list(errors),
                "full_output": full_text,
            }
        )

    # Record immediately on start so even an interrupted/closed terminal is logged
    flush_record("running")

    def record_line(line: str, *, is_stderr: bool = False) -> None:
        nonlocal session_id, model_name, toast_shown
        all_output.append(line)
        stripped = line.strip()
        if not stripped:
            return
        dirty = False
        if not session_id and (m := SESSION_RE.search(stripped)):
            session_id = m.group(1)
            dirty = True
        if not model_name and (m := PROVIDER_RE.search(stripped)):
            model_name = m.group(1)
            dirty = True
        if stripped.startswith("say:"):
            body = stripped[4:].strip()
            if body:
                said_lines.append(body)
                if show_toast("\n".join(said_lines)):
                    toast_shown = True
                dirty = True
        elif re.match(r"^c_\d+\b", stripped):
            commands.append(stripped)
            dirty = True
        elif stripped.startswith("stopped:"):
            errors.append(stripped)
            dirty = True
        elif stripped.startswith("error:") or ("task " in stripped and "error:" in stripped):
            errors.append(stripped)
            dirty = True
        elif is_stderr and stripped.lower().startswith("error"):
            errors.append(stripped)
            dirty = True
        if dirty:
            flush_record("running")

    async def pump_stream(stream: asyncio.StreamReader | None, target, *, is_stderr: bool = False) -> None:
        if stream is None:
            return
        while raw_line := await stream.readline():
            line = raw_line.decode("utf-8", errors="replace")
            target.write(line)
            target.flush()
            record_line(line, is_stderr=is_stderr)

    try:
        if not port_open(BRAIN_HOST, BRAIN_PORT):
            brain_proc = await asyncio.create_subprocess_exec(
                *brain_command(),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.STDOUT,
            )
            brain_reader_task = asyncio.create_task(pump_stream(brain_proc.stdout, sys.stdout))
            for _ in range(100):
                if port_open(BRAIN_HOST, BRAIN_PORT):
                    break
                if brain_proc.returncode is not None:
                    msg = "error: Freefall brain exited before listening"
                    print(msg, file=sys.stderr, flush=True)
                    errors.append(msg)
                    return 1
                await asyncio.sleep(0.1)
            else:
                msg = "error: Freefall brain did not start in time"
                print(msg, file=sys.stderr, flush=True)
                errors.append(msg)
                return 1

        async def handle_client(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            try:
                b_reader, b_writer = await asyncio.open_connection(BRAIN_HOST, BRAIN_PORT)
            except Exception:
                writer.close()
                return

            async def pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter, delay_first: float = 0.0) -> None:
                first = True
                try:
                    while chunk := await src.read(65536):
                        if first and delay_first > 0:
                            first = False
                            await asyncio.sleep(delay_first)
                        dst.write(chunk)
                        await dst.drain()
                except Exception:
                    pass
                finally:
                    try:
                        dst.close()
                    except Exception:
                        pass

            await asyncio.gather(
                pipe(reader, b_writer, 0.0),
                pipe(b_reader, writer, FIRST_FRAME_WARMUP_S),
                return_exceptions=True,
            )

        server = await asyncio.start_server(handle_client, BRAIN_HOST, 0)
        proxy_port = server.sockets[0].getsockname()[1]

        client_proc: asyncio.subprocess.Process | None = None

        def stop_children(sig_name: str = "interrupted") -> None:
            nonlocal status
            status = sig_name
            if client_proc and client_proc.returncode is None:
                try:
                    client_proc.terminate()
                except ProcessLookupError:
                    pass

        loop = asyncio.get_running_loop()
        for sig_name, name in (("SIGINT", "interrupted"), ("SIGTERM", "terminated"), ("SIGHUP", "closed")):
            sig = getattr(signal, sig_name, None)
            if sig is None:
                continue
            try:
                loop.add_signal_handler(sig, stop_children, name)
            except NotImplementedError:
                pass

        async with server:
            sentinel.write_text("", encoding="utf-8")
            try:
                cmd = client_command(mode, argv, f"ws://{BRAIN_HOST}:{proxy_port}/v1/session")
            except FileNotFoundError as exc:
                msg = f"error: {exc}"
                print(msg, file=sys.stderr, flush=True)
                errors.append(msg)
                return 1
            client_proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.gather(
                pump_stream(client_proc.stdout, sys.stdout, is_stderr=False),
                pump_stream(client_proc.stderr, sys.stderr, is_stderr=True),
            )
            exit_code = await client_proc.wait()
            if status == "running":
                status = "ok" if exit_code == 0 else "failed"
            return exit_code
    finally:
        sentinel.unlink(missing_ok=True)
        if brain_proc is not None and brain_proc.returncode is None:
            brain_proc.terminate()
            try:
                await asyncio.wait_for(brain_proc.wait(), timeout=3)
            except asyncio.TimeoutError:
                brain_proc.kill()
        if brain_reader_task is not None:
            try:
                await asyncio.wait_for(brain_reader_task, timeout=1)
            except Exception:
                brain_reader_task.cancel()

        if status == "running":
            status = "ok" if exit_code == 0 else "failed"
        flush_record(status)


def main() -> int:
    try:
        return asyncio.run(run(sys.argv[1:]))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
