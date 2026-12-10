"""Capture only the native Tk window for a prepared demonstration library on Windows."""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

from flight_analyzer.desktop import launch


def capture(library: Path, output: Path, model: Path | None) -> None:
    import tkinter as tk

    from PIL import ImageGrab

    if sys.platform != "win32":
        raise ValueError("This capture uses a Windows window handle")
    if not library.is_dir():
        raise ValueError("Supply a prepared demonstration library directory")
    original_loop = tk.Tk.mainloop
    errors = []

    def mainloop(root):
        def take_image():
            try:
                root.update_idletasks()
                hwnd = int(root.tk.call("wm", "frame", root._w), 0)
                # PrintWindow with this top-level handle excludes the rest of the desktop.
                snapshot = ImageGrab.grab(window=hwnd)
                if snapshot.getbbox() is None:
                    raise RuntimeError("The native window did not produce any visible pixels")
                output.parent.mkdir(parents=True, exist_ok=True)
                snapshot.save(output)
            except Exception as exc:
                errors.append(exc)
            finally:
                root.destroy()

        # Let Tk finish geometry negotiation and complete the native first paint.
        root.after(400, take_image)
        original_loop(root)

    with patch.object(tk.Tk, "mainloop", mainloop):
        launch(library, model)
    if errors:
        raise errors[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "library",
        type=Path,
        help="Public demonstration data only; the library path appears in the image",
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    args = parser.parse_args()
    capture(args.library, args.output, args.model)
