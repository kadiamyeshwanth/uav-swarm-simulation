"""Record clip 3 (dashboard "FastEnv live" tab, Play at 4x until the final line) without OBS.

    set PYTHONPATH=tools\\pylib;.
    venv_fresh\\Scripts\\python.exe scripts\\record_clip_fastenv.py

Opens the dashboard in replay mode (no simulator), selects the FastEnv live tab, presses Play, grabs the window
at about 12 frames per second until the final comparison line appears (or 150 s), and writes
presentation/clips/clip_3_fastenv.mp4. It changes nothing in the dashboard code. Seeds: tuning seeds only
(chosen by the tab itself).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import ImageGrab

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from swarmsar.ui.demo_dashboard import Dashboard, ReplaySource, _dpi_aware  # noqa: E402

OUT = ROOT / "presentation" / "clips" / "clip_3_fastenv.mp4"
FPS, MAX_S, TAIL_S = 12, 150, 3.0


def main() -> None:
    _dpi_aware()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    app = Dashboard(ReplaySource(5, 10.0), "")
    nb = next(w for w in app.winfo_children() if isinstance(w, ttk.Notebook))
    nb.select(app.tab_fe)
    app.attributes("-topmost", True)
    app.update()
    st = {"writer": None, "t0": time.time(), "done_at": None, "frames": 0, "played": False}

    def frame() -> None:
        now = time.time()
        if not st["played"] and now - st["t0"] > 2.0:
            st["played"] = True
            app.fe_tab.toggle()
        x, y, w, h = app.winfo_rootx(), app.winfo_rooty(), app.winfo_width(), app.winfo_height()
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        if st["writer"] is None:
            st["writer"] = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (arr.shape[1], arr.shape[0]))
        st["writer"].write(arr)
        st["frames"] += 1
        final = app.fe_tab.final.cget("text").strip()
        if final and st["done_at"] is None:
            st["done_at"] = now
        if (st["done_at"] and now - st["done_at"] > TAIL_S) or now - st["t0"] > MAX_S:
            st["writer"].release()
            print(f"saved {OUT} frames={st['frames']} final_line={'yes' if final else 'NO (timeout)'}")
            app.destroy()
            return
        app.after(int(1000 / FPS), frame)

    app.after(500, frame)
    app.mainloop()


if __name__ == "__main__":
    main()
