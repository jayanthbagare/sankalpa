"""What differs between Linux (Hyprland) and Windows, in one place."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

IS_WINDOWS = os.name == "nt"
PROJECT_DIR = Path(__file__).resolve().parent.parent
WIN_DIR = PROJECT_DIR / "src" / "win"


def venv_python(venv: Path, windowed: bool = False) -> Path:
    """The interpreter of a virtualenv (pythonw on Windows: no console window)."""
    if IS_WINDOWS:
        return venv / "Scripts" / ("pythonw.exe" if windowed else "python.exe")
    return venv / "bin" / "python"


def detached() -> dict:
    """Popen arguments for a child that outlives its parent."""
    if IS_WINDOWS:
        return {"creationflags": subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP}
    return {"start_new_session": True}


def hidden() -> dict:
    """Popen arguments for a console program that must not flash a window."""
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if IS_WINDOWS else {}


def win_script(name: str, venv: Path | None = None) -> list[str]:
    """The command for one of src/win's window programs."""
    python = venv_python(venv, windowed=True) if venv else Path(sys.executable).with_name("pythonw.exe")
    if not python.is_file():
        python = Path(sys.executable)
    return [str(python), str(WIN_DIR / name)]


def foreground_window() -> str:
    """The title of the window that has the keyboard (Windows)."""
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.GetForegroundWindow()
        buf = ctypes.create_unicode_buffer(200)
        user32.GetWindowTextW(hwnd, buf, 200)
        return buf.value
    except Exception:
        return ""
