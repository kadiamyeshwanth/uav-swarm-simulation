"""Record demo clips 1 and 2 without OBS or Game Bar (screen grab of one window at a time).

    set PYTHONPATH=tools\\pylib;.
    venv_fresh\\Scripts\\python.exe scripts\\record_demo_clips.py

Needs the simulator closed at the start and about 3 GB free RAM. Steps (see DEMO.md):
  1. start the packaged build (launch_demo.ps1 -Drones 5 -SkyFix) and wait for its window;
  2. clip 1: run_demo_mission.py --once, grab the game window until the mission ends -> demo_video.mp4;
  3. clip 2: a second mission with the live dashboard (Live mission tab, then Drone cameras tab), grab the
     dashboard window until the mission ends -> clip_2_cameras.mp4;
  4. close the game and the helper processes this script started.
Nothing here changes the simulator, the mission rule or the dashboard code. Everything on screen is what the real
demo shows (distance-rule confirmation, scripted patrol).
"""
from __future__ import annotations

import ctypes
import subprocess
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path
from tkinter import ttk

import cv2
import numpy as np
from PIL import ImageGrab

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
CLIPS = ROOT / "presentation" / "clips"
PY = str(ROOT / "venv_fresh" / "Scripts" / "python.exe")
FPS = 10
user32 = ctypes.windll.user32


def find_window(sub: str):
    found = []

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def cb(hwnd, _l):
        if user32.IsWindowVisible(hwnd):
            n = user32.GetWindowTextLengthW(hwnd)
            if n:
                buf = ctypes.create_unicode_buffer(n + 1)
                user32.GetWindowTextW(hwnd, buf, n + 1)
                if sub.lower() in buf.value.lower():
                    found.append(hwnd)
        return True

    user32.EnumWindows(cb, 0)
    return found[0] if found else None


def window_rect(hwnd):
    r = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(r))
    return r.left, r.top, r.right, r.bottom


def start_mission():
    p = subprocess.Popen([PY, "-u", "scripts/run_demo_mission.py", "--once"], cwd=ROOT, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    lines, started = [], threading.Event()

    def pump():
        for ln in p.stdout:
            lines.append(ln.rstrip())
            if "MISSION STARTED" in ln:
                started.set()

    threading.Thread(target=pump, daemon=True).start()
    if not started.wait(90):
        p.kill()
        raise RuntimeError("mission did not start in 90 s: " + " | ".join(lines[-4:]))
    return p, lines


def grab_game(hwnd, out: Path, proc, max_s: float) -> int:
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.5)
    w = None
    n, t0 = 0, time.time()
    while time.time() - t0 < max_s and proc.poll() is None:
        l, t, r, b = window_rect(hwnd)
        img = ImageGrab.grab(bbox=(l, t, r, b))
        arr = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
        if w is None:
            w = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (arr.shape[1], arr.shape[0]))
            size = (arr.shape[1], arr.shape[0])
        if (arr.shape[1], arr.shape[0]) == size:
            w.write(arr)
            n += 1
        time.sleep(max(0.0, 1.0 / FPS - 0.03))
    if w:
        w.release()
    return n


def clip_dashboard(out: Path, proc, max_s: float) -> int:
    from swarmsar.ui.demo_dashboard import DEFAULT_FOG_DENSITY, AirSimSource, Dashboard, _dpi_aware
    _dpi_aware()
    app = Dashboard(AirSimSource(radius=10.0, fog_density=DEFAULT_FOG_DENSITY), "")
    nb = next(w for w in app.winfo_children() if isinstance(w, ttk.Notebook))
    app.attributes("-topmost", True)
    app.update()
    st = {"w": None, "n": 0, "t0": time.time(), "end": None, "cam": False}

    def frame():
        now = time.time()
        if not st["cam"] and now - st["t0"] > 25:
            st["cam"] = True
            nb.select(app.tab_cam)
        x, y, w, h = app.winfo_rootx(), app.winfo_rooty(), app.winfo_width(), app.winfo_height()
        arr = cv2.cvtColor(np.asarray(ImageGrab.grab(bbox=(x, y, x + w, y + h))), cv2.COLOR_RGB2BGR)
        if st["w"] is None:
            st["w"] = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (arr.shape[1], arr.shape[0]))
        st["w"].write(arr)
        st["n"] += 1
        if proc.poll() is not None and st["end"] is None:
            st["end"] = now
        if (st["end"] and now - st["end"] > 4) or now - st["t0"] > max_s:
            st["w"].release()
            app.destroy()
            return
        app.after(int(1000 / FPS), frame)

    app.after(500, frame)
    app.mainloop()
    return st["n"]


def main() -> None:
    CLIPS.mkdir(parents=True, exist_ok=True)
    if find_window("SwarmSARMountains"):
        sys.exit("a SwarmSAR window is already open: close the simulator first")
    subprocess.Popen(["powershell", "-NoProfile", "-File", "scripts/launch_demo.ps1", "-Drones", "5", "-SkyFix"],
                     cwd=ROOT)
    hwnd = None
    for _ in range(90):
        time.sleep(1)
        hwnd = find_window("SwarmSARMountains")
        if hwnd:
            break
    if not hwnd:
        sys.exit("game window did not appear")
    time.sleep(25)  # level load (about 16 s in the rehearsal) plus margin
    try:
        p, lines = start_mission()
        n1 = grab_game(hwnd, CLIPS / "demo_video.mp4", p, 120)
        print("clip 1 frames", n1, "mission:", lines[-2:] if lines else "")
        p.wait(timeout=60) if p.poll() is None else None
        time.sleep(3)
        p, lines = start_mission()
        n2 = clip_dashboard(CLIPS / "clip_2_cameras.mp4", p, 120)
        print("clip 2 frames", n2, "mission:", lines[-2:] if lines else "")
        if p.poll() is None:
            p.kill()
    finally:
        subprocess.call(["taskkill", "/IM", "SwarmSARMountains-Win64-Shipping.exe", "/F"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.call(["taskkill", "/IM", "SwarmSARMountains.exe", "/F"], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main()
