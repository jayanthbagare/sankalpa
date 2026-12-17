"""A toast on Windows: toast.py [--title T] [--duration S] [--opacity O] TEXT.
A small dark window at the bottom right, on top, that takes no focus and
goes away by itself (or on a click)."""

from __future__ import annotations

import argparse
import ctypes
import sys
import tkinter as tk


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--title", default="Sankalpa")
    parser.add_argument("--duration", type=float, default=6.0)
    parser.add_argument("--opacity", type=float, default=0.9)
    parser.add_argument("text")
    args = parser.parse_args()
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass
    root = tk.Tk()
    root.overrideredirect(True)
    root.attributes("-topmost", True)
    root.attributes("-alpha", max(0.3, min(1.0, args.opacity + 0.3)))
    root.configure(bg="#14181f")
    frame = tk.Frame(root, bg="#14181f", padx=18, pady=14)
    frame.pack()
    tk.Label(frame, text=args.title, bg="#14181f", fg="#ff730d", font=("Segoe UI", 11, "bold"), anchor="w").pack(fill="x")
    tk.Label(
        frame, text=args.text[:900], bg="#14181f", fg="#f2f2f2", font=("Segoe UI", 12), wraplength=520, justify="left", anchor="w"
    ).pack(fill="x")
    root.update_idletasks()
    w, h = root.winfo_reqwidth(), root.winfo_reqheight()
    root.geometry(f"+{root.winfo_screenwidth() - w - 28}+{root.winfo_screenheight() - h - 80}")
    try:  # never take the keyboard from the window being used
        hwnd = ctypes.windll.user32.GetParent(root.winfo_id()) or root.winfo_id()
        style = ctypes.windll.user32.GetWindowLongW(hwnd, -20)
        ctypes.windll.user32.SetWindowLongW(hwnd, -20, style | 0x08000000 | 0x80)
    except Exception:
        pass
    root.bind("<Button-1>", lambda _e: root.destroy())
    root.after(int(max(1.5, args.duration) * 1000), root.destroy)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
