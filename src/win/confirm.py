"""Freefall's safety question on Windows: confirm.py QUESTION SECONDS.
A Yes / No box on top of everything; exit status 0 only for Yes. No answer
in time is No."""

from __future__ import annotations

import ctypes
import sys

IDYES = 6
MB_YESNO, MB_ICONWARNING, MB_DEFBUTTON2, MB_SYSTEMMODAL, MB_SETFOREGROUND = 0x4, 0x30, 0x100, 0x1000, 0x10000


def main() -> int:
    question = sys.argv[1] if len(sys.argv) > 1 else ""
    try:
        seconds = max(5, min(120, int(float(sys.argv[2]))))
    except (IndexError, ValueError):
        seconds = 30
    if not question.strip():
        return 1
    text = f"Sankalpa wants to:\n\n{question[:600]}\n\nAllow it? (No is chosen after {seconds} seconds.)"
    flags = MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_SYSTEMMODAL | MB_SETFOREGROUND
    answer = ctypes.windll.user32.MessageBoxTimeoutW(None, text, "Sankalpa · Allow?", flags, 0, seconds * 1000)
    return 0 if answer == IDYES else 1


if __name__ == "__main__":
    sys.exit(main())
