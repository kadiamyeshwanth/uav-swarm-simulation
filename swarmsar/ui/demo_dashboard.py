"""SwarmSAR mission-control dashboard for the live demo (tkinter, dark theme, 1366x768).

Run (replay mode, no simulator needed):
    venv_fresh\\Scripts\\python.exe -m swarmsar.ui.demo_dashboard
Run against a running AirSim (packaged build, scripts\\launch_demo.ps1):
    venv_fresh\\Scripts\\python.exe -m swarmsar.ui.demo_dashboard --live --confirm-radius 10

Integrity: every number comes from a results file, from the live simulator, or from a
formula in the repo that is labelled "modelled". Replay mode is synthetic and says so
on screen. Final-evaluation seeds and results/superseded_unfair are never read.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

ROOT = Path(__file__).resolve().parents[2]
TABLES = ROOT / "results" / "tables"
PILOT = ROOT / "outputs" / "eval" / "pilot"

# ── palette / type ────────────────────────────────────────────────────────────
BG, PANEL, PANEL2, BORDER = "#12161c", "#1a2028", "#202833", "#2c3542"
TEXT, DIM, FAINT = "#d9dfe7", "#8b97a6", "#5d6978"
ACCENT, GREEN, AMBER, RED, VIOLET = "#4c9be8", "#5fb878", "#e0a646", "#d9594c", "#9b86d8"
FONT = "Segoe UI"
F_BODY, F_SMALL, F_H = (FONT, 10), (FONT, 9), (FONT, 11, "bold")
F_KPI, F_TITLE, F_MONO = (FONT, 20, "bold"), (FONT, 15, "bold"), ("Consolas", 9)

METHODS = ["random", "star_sweep", "lawnmower", "greedy", "mha_ppo", "gnn_ppo", "gnn_ppo_nocomm"]
LABEL = {"random": "Random", "star_sweep": "Star sweep", "lawnmower": "Lawnmower (tuned)",
         "greedy": "Greedy (tuned)", "mha_ppo": "MHA-PPO", "gnn_ppo": "GNN-PPO",
         "gnn_ppo_nocomm": "GNN-PPO no-comm"}
COLOR = {"random": "#6b7686", "star_sweep": "#8b97a6", "lawnmower": AMBER, "greedy": "#c7a56a",
         "mha_ppo": VIOLET, "gnn_ppo": ACCENT, "gnn_ppo_nocomm": "#3b6f9e"}
METRICS = [("time_to_all_rescued_s", "Time to all rescued (s)", True),
           ("coverage_pct", "Coverage (%)", False),
           ("collisions", "Collisions per episode", True),
           ("energy_wh", "Energy (Wh)", True),
           ("rescue_success_rate", "Rescue success rate", False)]  # (key, title, lower is better)
SETUPS = {"main": "Main (trained setup)", "parity": "Parity (original settings)", "area": "Area (uniform victims)"}
FOOTER = ("Live demo: victims are confirmed by a distance rule with a simulated detector on mannequins. "
          "The trained policies were never run in Unreal. All comparison results are FastEnv (point-mass) simulations.\n"
          "Unreal demo uses the scripted star sweep; trained policies not yet run in Unreal (future work)")


DEFAULT_FOG_DENSITY = 0.218   # configs/SCENARIOS.md "fog densities to test" for smoke; a parameter, NOT a visibility


def scenario_hours() -> dict:
    """Local solar hours of the clear and night presets from configs/scenarios.yaml."""
    import yaml
    sc = yaml.safe_load((ROOT / "configs" / "scenarios.yaml").read_text(encoding="utf-8"))["scenarios"]
    return {"clear": float(sc["clear"]["time_of_day_h"]), "night": float(sc["night"]["time_of_day_h"])}


def thermal_colour(im):
    """Hot-colour rendering of an AirSim Infrared frame (display only; the frame itself is label-driven)."""
    from PIL import ImageOps
    g = ImageOps.autocontrast(im.convert("L"), cutoff=1)
    return ImageOps.colorize(g, black="#06030c", mid="#c0392b", white="#fff4b8").convert("RGB")


def _read_mission():
    """Last mission record written by scripts/run_demo_mission.py, or None (never raises)."""
    try:
        from swarmsar.demo_control import read_mission
        return read_mission()
    except Exception:
        return None


def spawn_offsets(client) -> dict:
    """Per-vehicle spawn offsets (X, Y in metres) from AirSim's settings. In the packaged build
    simGetVehiclePose and getMultirotorState both give drone-local positions, so the offset is
    added to get the frame the mannequins (simGetObjectPose) are in. Any failure gives no offsets."""
    import json
    try:
        veh = json.loads(client.getSettingsString()).get("Vehicles", {})
        return {n: (float(v.get("X", 0.0)), float(v.get("Y", 0.0))) for n, v in veh.items()}
    except Exception:
        return {}


class Tip:
    """Minimal tooltip for a widget (also shown on disabled children of a frame)."""

    def __init__(self, widget, text):
        self.w, self.text, self.tw = widget, text, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")

    def show(self, _e=None):
        if self.tw or not self.text:
            return
        self.tw = tk.Toplevel(self.w)
        self.tw.wm_overrideredirect(True)
        self.tw.wm_geometry(f"+{self.w.winfo_rootx() + 10}+{self.w.winfo_rooty() + self.w.winfo_height() + 4}")
        tk.Label(self.tw, text=self.text, bg=PANEL2, fg=TEXT, font=F_SMALL, relief="solid", borderwidth=1,
                 padx=8, pady=4).pack()

    def hide(self, _e=None):
        if self.tw:
            self.tw.destroy()
            self.tw = None


def fnum(x, nd=1):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if math.isnan(v) else f"{v:.{nd}f}"


def read_csv(path: Path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── reusable canvas widgets ───────────────────────────────────────────────────
class Chart(tk.Canvas):
    """Canvas that redraws itself via ``self.draw_fn(canvas, w, h)`` on resize."""

    def __init__(self, parent, draw_fn=None, **kw):
        super().__init__(parent, bg=PANEL, highlightthickness=0, **kw)
        self.draw_fn = draw_fn
        self.bind("<Configure>", lambda _e: self.redraw())

    def redraw(self):
        self.delete("all")
        w, h = self.winfo_width(), self.winfo_height()
        if self.draw_fn and w > 40 and h > 40:
            self.draw_fn(self, w, h)


def nice_max(v):
    if v <= 0:
        return 1.0
    e = 10 ** math.floor(math.log10(v))
    for m in (1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10):
        if v <= m * e:
            return m * e
    return 10 * e


def axes(c, w, h, ymax, ytitle, xl=52, xr=14, xt=14, xb=34, ticks=5):
    pw, ph = w - xl - xr, h - xt - xb
    for i in range(ticks + 1):
        y = xt + ph - ph * i / ticks
        c.create_line(xl, y, xl + pw, y, fill=BORDER)
        c.create_text(xl - 6, y, text=f"{ymax * i / ticks:g}", fill=DIM, font=F_SMALL, anchor="e")
    c.create_text(10, xt + ph / 2, text=ytitle, fill=DIM, font=F_SMALL, angle=90)
    return xl, xt, pw, ph


def line_plot(c, w, h, series, xmax, ymax, xtitle, ytitle, hline=None, hline_label=""):
    """series: list of (label, colour, [(x, y)...], dash)."""
    xl, xt, pw, ph = axes(c, w, h, ymax, ytitle, xb=44)
    for i in range(6):
        x = xl + pw * i / 5
        c.create_text(x, xt + ph + 12, text=f"{xmax * i / 5:g}", fill=DIM, font=F_SMALL)
    c.create_text(xl + pw / 2, xt + ph + 30, text=xtitle, fill=DIM, font=F_SMALL)
    if hline is not None:
        y = xt + ph - ph * hline / ymax
        c.create_line(xl, y, xl + pw, y, fill=RED, dash=(5, 3))
        c.create_text(xl + pw - 4, y - 8, text=hline_label, fill=RED, font=F_SMALL, anchor="e")
    lx = xl + 8
    for lab, col, pts, dash in series:
        xy = [v for x, y in pts for v in (xl + pw * x / xmax, xt + ph - ph * min(y, ymax) / ymax)]
        if len(xy) >= 4:
            c.create_line(*xy, fill=col, width=2, dash=dash or ())
        c.create_line(lx, xt + 8, lx + 18, xt + 8, fill=col, width=2, dash=dash or ())
        c.create_text(lx + 22, xt + 8, text=lab, fill=TEXT, font=F_SMALL, anchor="w")
        lx += 52 + 7 * len(lab)


def card(parent, title=None, **kw):
    f = tk.Frame(parent, bg=PANEL, highlightbackground=BORDER, highlightthickness=1, **kw)
    if title:
        tk.Label(f, text=title.upper(), bg=PANEL, fg=DIM, font=(FONT, 8, "bold"), anchor="w").pack(
            fill="x", padx=10, pady=(7, 0))
    return f


# ── telemetry sources ─────────────────────────────────────────────────────────
class Snapshot(dict):
    """t, drones{id:{x,y,z,speed,battery|None,state}}, victims[(x,y,confirmed)], collisions, coverage, events[]"""


class ReplaySource:
    """Synthetic lawnmower-like motion. NOT a measurement; labelled DEMO REPLAY on screen.
    Battery uses the linear energy model of fast_env (modelled)."""
    mode = "DEMO REPLAY"
    detail = "synthetic motion, not a simulation measurement"
    battery_kind = "modelled"

    def __init__(self, n=5, radius=10.0, seed=1):
        import random
        from swarmsar.env.fast_env import EnergyConfig
        self.e, self.n, self.R, self.t0 = EnergyConfig(), n, radius, time.time()
        rnd = random.Random(seed)
        self.victims = [[rnd.uniform(-70, 70), rnd.uniform(-70, 70), False] for _ in range(3)]
        self.soc = [rnd.uniform(0.6, 1.0) * 100 for _ in range(n)]
        self.cells, self.last_t = set(), 0.0
        self.coll = 0
        self.conf = []

    def poll(self) -> Snapshot:
        t = (time.time() - self.t0) * 3.0  # 3x speed-up so a minute shows the whole story
        dt, self.last_t = t - self.last_t, t
        lane = 160.0 / self.n
        drones, ev = {}, []
        for i in range(self.n):
            x0 = -80 + lane * (i + 0.5)
            ph = (t * 8.0) % 320.0
            y = -80 + ph if ph < 160 else 80 - (ph - 160)
            vy = 8.0 if ph < 160 else -8.0
            x = x0 + 4 * math.sin(t / 7 + i)
            sp = math.hypot(vy, 4 / 7 * math.cos(t / 7 + i))
            wh = (self.e.hover_w + self.e.payload_w + self.e.speed_w_per_ms * sp) * dt / 3600
            self.soc[i] = max(0.0, self.soc[i] - wh / self.e.capacity_wh * 100)
            drones[f"Drone{i + 1}"] = dict(x=x, y=y, z=-25.0, speed=sp, battery=self.soc[i],
                                           state="SWEEP")
            for gx in range(int(x - 8) // 2, int(x + 8) // 2 + 1):
                for gy in range(int(y - 8) // 2, int(y + 8) // 2 + 1):
                    if (gx * 2 - x) ** 2 + (gy * 2 - y) ** 2 <= 64:
                        self.cells.add((gx, gy))
            for k, v in enumerate(self.victims):
                if not v[2] and math.hypot(v[0] - x, v[1] - y) <= self.R:
                    v[2] = True
                    self.conf.append(dict(victim=k + 1, drone=f"Drone{i + 1}", t=t,
                                          dist=math.hypot(v[0] - x, v[1] - y)))
                    ev.append(f"Victim {k + 1} confirmed by Drone{i + 1} (distance rule)")
        cov = 100.0 * len(self.cells) / (80 * 80)  # 160 m x 160 m area, 2 m cells
        return Snapshot(t=t, drones=drones, victims=[tuple(v) for v in self.victims],
                        collisions=self.coll, coverage=min(cov, 100.0), events=ev,
                        confirmations=list(self.conf), frames={})


class AirSimSource:
    """Polls a running AirSim: vehicle poses (world NED), collision info, mannequin poses.
    Battery is n/a (AirSim's default battery is not a measurement). Coverage is an estimate
    from a square camera footprint of half-width = altitude on a 2 m grid."""
    mode = "LIVE AIRSIM"
    detail = "telemetry from the running simulator"
    battery_kind = "n/a"

    def __init__(self, radius=10.0, area=160.0, ip="127.0.0.1", port=41451, fog_density=DEFAULT_FOG_DENSITY):
        from swarmsar.sim.airsim_client import airsim, connect
        self.asim = airsim
        self.c = connect(ip, port, timeout_s=10.0)
        self.names = sorted(self.c.listVehicles())
        objs = sorted(self.c.simListSceneObjects("Victim_.*"))
        self.v = []
        for o in objs:
            p = self.c.simGetObjectPose(o).position
            if math.hypot(p.x_val, p.y_val) < 1000:  # unused mannequins are parked far away
                self.v.append([p.x_val, p.y_val, False])
        self.R, self.area, self.cells, self.t0 = radius, area, set(), time.time()
        self.coll_seen = {n: 0 for n in self.names}
        self.coll = 0
        self.conf, self.cam_i = [], 0
        self.fog_density, self.scene, self.cmds = fog_density, None, queue.Queue()
        self.cam_mode = "rgb"
        self.spawn = spawn_offsets(self.c)
        self.mission_started = (_read_mission() or {}).get("started")   # restart handshake (swarmsar/demo_control.py)
        self.reset_flag = False

    def request_restart(self) -> None:
        """Ask scripts/run_demo_mission.py to start the whole simulation again (file handshake; no RPC here)."""
        from swarmsar.demo_control import request_restart
        request_restart()

    def _mission_restarted(self, m: dict) -> str:
        """A new mission record appeared: clear this dashboard's own counts and take the new victim positions."""
        self.mission_started = m.get("started")
        self.v = [[float(x), float(y), False] for x, y in m.get("victims", [])]
        self.conf, self.cells, self.coll = [], set(), 0
        for n in self.names:   # re-baseline so contacts before this point are not counted
            try:
                self.coll_seen[n] = self.c.simGetCollisionInfo(vehicle_name=n).time_stamp
            except Exception:
                self.coll_seen[n] = 0
        self.t0 = float(self.mission_started) if self.mission_started else time.time()
        self.reset_flag = True
        return f"Mission restarted (run {m.get('run', '?')}, seed {m.get('seed', '?')}): counts cleared"

    # Scenario control: the UI thread only queues a request; this poll thread owns the AirSim client
    # (not thread-safe) and applies it with the existing SceneController helpers. Look only: the mission
    # and the distance rule are untouched.
    def request_scene(self, mode: str) -> None:
        self.cmds.put(mode)

    def _apply_scene(self, mode: str) -> str:
        try:
            if self.scene is None:
                from swarmsar.sim.scene import SceneController
                self.scene = SceneController(self.c)
            hours = scenario_hours()
            if mode == "night":
                self.scene.set_time_of_day(hours["night"])
                self.scene.set_fog(0.0)
                return f"Scenario: NIGHT (hour {hours['night']:g} from configs/scenarios.yaml), look only"
            if mode == "fog":
                self.scene.set_time_of_day(hours["clear"])
                self.scene.set_fog(self.fog_density)
                return (f"Scenario: FOG (density parameter {self.fog_density:g}, uncalibrated, not a visibility "
                        f"in metres), look only")
            self.scene.set_time_of_day(hours["clear"])
            self.scene.set_fog(0.0)
            return f"Scenario: {'RESET' if mode == 'reset' else 'DAY'} (hour {hours['clear']:g}, fog off)"
        except Exception as e:  # never crash the dashboard on an RPC or config failure
            return f"Scenario error ({mode}): {type(e).__name__}: {e}"

    def set_camera(self, mode: str) -> None:
        """rgb | thermal | both (UI thread sets a plain string; the poll thread reads it)."""
        if mode in ("rgb", "thermal", "both"):
            self.cam_mode = mode

    def _frame(self):
        """One drone's camera per poll (round robin), so polling stays fast. Thermal = AirSim's Infrared image,
        which in this project is driven by segmentation labels (simulated, not a thermal measurement)."""
        import io

        from PIL import Image
        n = self.names[self.cam_i % len(self.names)]
        self.cam_i += 1
        mode = getattr(self, "cam_mode", "rgb")
        kinds = (["rgb"] if mode in ("rgb", "both") else []) + (["thermal"] if mode in ("thermal", "both") else [])
        types = {"rgb": self.asim.ImageType.Scene, "thermal": self.asim.ImageType.Infrared}
        r = self.c.simGetImages([self.asim.ImageRequest("0", types[k], False, True) for k in kinds], vehicle_name=n)
        if not r or len(r) < len(kinds):
            return {}
        ims = []
        for k, resp in zip(kinds, r, strict=False):
            if not resp.image_data_uint8:
                return {}
            im = Image.open(io.BytesIO(resp.image_data_uint8)).convert("RGB")
            ims.append(thermal_colour(im) if k == "thermal" else im)
        if len(ims) == 1:
            return {n: ims[0].resize((400, 300))}
        both = Image.new("RGB", (640, 240))
        for q, im in enumerate(ims):
            both.paste(im.resize((320, 240)), (q * 320, 0))
        return {n: both}

    def poll(self) -> Snapshot:
        drones, ev = {}, []
        while True:
            try:
                ev.append(self._apply_scene(self.cmds.get_nowait()))
            except queue.Empty:
                break
        m = _read_mission()
        if m and m.get("started") != self.mission_started:
            ev.append(self._mission_restarted(m))
        for n in self.names:
            p = self.c.simGetVehiclePose(n).position
            ox, oy = self.spawn.get(n, (0.0, 0.0))
            px, py = p.x_val + ox, p.y_val + oy      # drone-local pose + spawn offset = world frame
            st = self.c.getMultirotorState(vehicle_name=n)
            vel = st.kinematics_estimated.linear_velocity
            ci = self.c.simGetCollisionInfo(vehicle_name=n)
            if ci.has_collided and ci.time_stamp != self.coll_seen[n]:
                self.coll_seen[n] = ci.time_stamp
                self.coll += 1
                ev.append(f"Collision: {n}")
            drones[n] = dict(x=px, y=py, z=p.z_val, speed=math.hypot(vel.x_val, vel.y_val),
                             battery=None, state="FLYING" if abs(p.z_val) > 1.0 else "GROUND")
            r = max(2.0, abs(p.z_val))
            for gx in range(int(px - r) // 2, int(px + r) // 2 + 1):
                for gy in range(int(py - r) // 2, int(py + r) // 2 + 1):
                    self.cells.add((gx, gy))
            for k, v in enumerate(self.v):
                if not v[2] and math.hypot(v[0] - px, v[1] - py) <= self.R:
                    v[2] = True
                    self.conf.append(dict(victim=k + 1, drone=n, t=time.time() - self.t0,
                                          dist=math.hypot(v[0] - px, v[1] - py)))
                    ev.append(f"Victim {k + 1} confirmed by {n} (distance rule, R={self.R:g} m)")
        cov = 100.0 * len(self.cells) / (self.area / 2) ** 2
        try:
            frames = self._frame()
        except Exception as e:  # a camera failure must not stop telemetry
            frames = {}
            ev.append(f"camera error: {type(e).__name__}")
        reset, self.reset_flag = self.reset_flag, False
        return Snapshot(t=time.time() - self.t0, drones=drones, victims=[tuple(v) for v in self.v],
                        collisions=self.coll, coverage=min(cov, 100.0), events=ev,
                        confirmations=list(self.conf), frames=frames, reset=reset)


def _dpi_aware():
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


# ── application ───────────────────────────────────────────────────────────────
class Dashboard(tk.Tk):
    def __init__(self, source=None, source_error="", gnn_ckpt=None):
        super().__init__()
        self.title("SwarmSAR Mission Control")
        k = self.winfo_fpixels("1i") / 96.0  # design size is 1366x768 logical pixels
        self.geometry(f"{min(int(1366 * k), self.winfo_screenwidth())}x{min(int(768 * k), self.winfo_screenheight() - 40)}+0+0")
        self.configure(bg=BG)
        self.source, self.q = source, queue.Queue()
        self.hist = {"cov": [], "spd": [], "t": []}
        self.trails = {}
        self.latest = None
        self._style()
        self._header(source_error)
        tk.Label(self, text=FOOTER, bg=BG, fg=DIM, font=F_SMALL, anchor="w", wraplength=1300,
                 justify="left").pack(side="bottom", fill="x", padx=14, pady=(0, 6))
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=12, pady=(0, 4))
        self.tab_live, self.tab_cmp = tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG)
        self.tab_pilot, self.tab_model = tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG)
        self.tab_fe, self.tab_cam = tk.Frame(nb, bg=BG), tk.Frame(nb, bg=BG)
        self.tab_final = tk.Frame(nb, bg=BG)
        for f, t in ((self.tab_live, "Live mission"), (self.tab_cam, "Drone cameras"),
                     (self.tab_fe, "FastEnv live"),
                     (self.tab_cmp, "Comparison"),
                     (self.tab_final, "Final results"),
                     (self.tab_pilot, "Pilot (tuning seeds)"), (self.tab_model, "Modelled curves")):
            nb.add(f, text=f"  {t}  ")
        self._build_live()
        self._build_cams()
        self._build_compare()
        self._build_pilot()
        self._build_model()
        from swarmsar.ui.fastenv_live import DEFAULT_CKPT, FastEnvTab  # torch loads only on first Play
        from swarmsar.ui.final_panel import FinalPanel
        self.final_panel = FinalPanel(self.tab_final)
        self.fe_tab = FastEnvTab(self.tab_fe, gnn_ckpt or DEFAULT_CKPT)
        if source:
            threading.Thread(target=self._worker, daemon=True).start()
        self.after(100, self._tick)

    # style
    def _style(self):
        s = ttk.Style(self)
        s.theme_use("clam")
        s.configure("TNotebook", background=BG, borderwidth=0)
        s.configure("TNotebook.Tab", background=PANEL, foreground=DIM, padding=(14, 7), font=F_BODY,
                    borderwidth=0)
        s.map("TNotebook.Tab", background=[("selected", PANEL2)], foreground=[("selected", TEXT)])
        s.configure("Treeview", background=PANEL, fieldbackground=PANEL, foreground=TEXT, rowheight=24,
                    font=F_BODY, borderwidth=0)
        s.configure("Treeview.Heading", background=PANEL2, foreground=DIM, font=(FONT, 9, "bold"),
                    relief="flat")
        s.map("Treeview", background=[("selected", BORDER)])
        s.configure("TCombobox", fieldbackground=PANEL2, background=PANEL2, foreground=TEXT,
                    selectbackground=PANEL2, selectforeground=TEXT, arrowcolor=TEXT, bordercolor=BORDER,
                    lightcolor=PANEL2, darkcolor=PANEL2)
        s.map("TCombobox", fieldbackground=[("readonly", PANEL2)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", PANEL2)], selectforeground=[("readonly", TEXT)])
        self.option_add("*TCombobox*Listbox.background", PANEL2)
        self.option_add("*TCombobox*Listbox.foreground", TEXT)
        s.configure("TNotebook", bordercolor=BG, lightcolor=BG, darkcolor=BG)
        s.configure("TNotebook.Tab", bordercolor=BG, lightcolor=PANEL, darkcolor=PANEL)
        s.configure("Treeview", bordercolor=BORDER, lightcolor=PANEL, darkcolor=PANEL)

    def _header(self, err):
        h = tk.Frame(self, bg=BG)
        h.pack(fill="x", padx=14, pady=(10, 8))
        tk.Label(h, text="SwarmSAR", bg=BG, fg=TEXT, font=F_TITLE).pack(side="left")
        tk.Label(h, text="  multi-UAV search and rescue  ·  mission control", bg=BG, fg=DIM,
                 font=F_BODY).pack(side="left", pady=(4, 0))
        src = self.source
        mode = src.mode if src else "NO SOURCE"
        col = GREEN if mode == "LIVE AIRSIM" else AMBER
        badge = tk.Label(h, text=f" {mode} ", bg=col, fg="#10141a", font=(FONT, 10, "bold"))
        badge.pack(side="right")
        detail = src.detail if src else (err or "live telemetry unavailable")
        tk.Label(h, text=detail, bg=BG, fg=DIM, font=F_SMALL).pack(side="right", padx=10)
        if err and src:
            tk.Label(h, text=err, bg=BG, fg=RED, font=F_SMALL).pack(side="right", padx=10)

    # ── tab 1: live ───────────────────────────────────────────────────────────
    def _build_live(self):
        t = self.tab_live
        t.columnconfigure(0, weight=3)
        t.columnconfigure(1, weight=2)
        t.rowconfigure(1, weight=1)
        kp = tk.Frame(t, bg=BG)
        kp.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(8, 8))
        self.kpi = {}
        for i, (k, lab) in enumerate((("t", "Mission time"), ("alive", "Drones"), ("cov", "Coverage (est.)"),
                                      ("vic", "Victims confirmed"), ("col", "Collisions"))):
            kp.columnconfigure(i, weight=1, uniform="k")
            c = card(kp, lab)
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 8, 0))
            v = tk.Label(c, text="n/a", bg=PANEL, fg=TEXT, font=F_KPI, anchor="w")
            v.pack(fill="x", padx=10, pady=(0, 8))
            self.kpi[k] = v
        mp = card(t, "Tactical map  (world NED, metres, north up)")
        mp.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.map = Chart(mp, self._draw_map)
        self.map.pack(fill="both", expand=True, padx=6, pady=6)
        right = tk.Frame(t, bg=BG)
        right.grid(row=1, column=1, sticky="nsew")
        right.rowconfigure(2, weight=1)
        right.columnconfigure(0, weight=1)
        dc = card(right, "Drones")
        dc.grid(row=0, column=0, sticky="ew")
        cols = ("id", "pos", "alt", "speed", "batt", "state")
        self.tree = ttk.Treeview(dc, columns=cols, show="headings", height=5)
        for c_, w_, tt in (("id", 64, "Drone"), ("pos", 110, "x, y (m)"), ("alt", 52, "Alt"),
                           ("speed", 62, "m/s"), ("batt", 90, "Battery"), ("state", 70, "State")):
            self.tree.heading(c_, text=tt)
            self.tree.column(c_, width=w_, anchor="w")
        self.tree.pack(fill="x", padx=8, pady=8)
        sc = card(right, "Trends")
        sc.grid(row=1, column=0, sticky="ew", pady=8)
        self.spark = Chart(sc, self._draw_spark, height=110)
        self.spark.pack(fill="x", padx=6, pady=6)
        lc = card(right, "Event log")
        lc.grid(row=2, column=0, sticky="nsew")
        self.log = tk.Text(lc, bg=PANEL, fg=TEXT, font=F_MONO, height=6, bd=0, highlightthickness=0,
                           state="disabled", wrap="word")
        self.log.pack(fill="both", expand=True, padx=8, pady=8)
        self.log.tag_config("t", foreground=FAINT)
        self._build_scenario(t)
        self._log(f"Dashboard started in {self.source.mode if self.source else 'no-source'} mode")

    # ── drone cameras ─────────────────────────────────────────────────────────
    def _build_cams(self):
        t = self.tab_cam
        t.columnconfigure((0, 1, 2), weight=1, uniform="c")
        t.rowconfigure((1, 2), weight=1, uniform="r")
        live = self.source is not None and self.source.mode == "LIVE AIRSIM"
        msg = ("Front camera (AirSim camera 0, Scene), one drone refreshed per poll." if live else
               "DEMO REPLAY: no simulator running, so there is no camera video. In live mode this tab "
               "streams each drone's real AirSim front camera.")
        top = tk.Frame(t, bg=BG)
        top.grid(row=0, column=0, columnspan=3, sticky="ew", pady=8)
        tk.Label(top, text=msg, bg=BG, fg=GREEN if live else AMBER, font=(FONT, 10, "bold"), anchor="w"
                 ).pack(side="left")
        self.cam_btns = []
        for label, mode in (("Both", "both"), ("Thermal", "thermal"), ("RGB", "rgb")):
            b = tk.Button(top, text=label, width=8, relief="flat", bg=PANEL2, fg=TEXT, font=F_BODY,
                          disabledforeground=FAINT, activebackground=BORDER, activeforeground=TEXT,
                          state="normal" if live else "disabled", command=lambda m=mode: self._camera(m))
            b.pack(side="right", padx=3)
            self.cam_btns.append(b)
        self.cam_note = tk.Label(top, text="", bg=BG, fg=DIM, font=F_SMALL)
        self.cam_note.pack(side="right", padx=10)
        self.cam_tiles, self.cam_imgs = {}, {}
        n = len(self.source.names) if live else (self.source.n if self.source else 5)
        names = list(self.source.names) if live else [f"Drone{i + 1}" for i in range(n)]
        for i, nm in enumerate(names[:5]):
            c = card(t, f"{nm}  ·  front camera")
            c.grid(row=1 + i // 3, column=i % 3, sticky="nsew", padx=(0 if i % 3 == 0 else 8, 0),
                   pady=(0, 8))
            lb = tk.Label(c, text="no frame yet" if live else "no camera in replay", bg="#0f1319", fg=FAINT,
                          font=F_SMALL)
            lb.pack(fill="both", expand=True, padx=6, pady=6)
            self.cam_tiles[nm] = lb
        c = card(t, "Victim confirmations  (distance rule)")
        c.grid(row=2, column=2, sticky="nsew", pady=(0, 8), padx=(8, 0))
        cols = ("v", "d", "t", "m")
        self.conf_tree = ttk.Treeview(c, columns=cols, show="headings", height=6)
        for c_, w_, tt in (("v", 50, "Victim"), ("d", 70, "By"), ("t", 66, "Time (s)"), ("m", 90, "Distance (m)")):
            self.conf_tree.heading(c_, text=tt)
            self.conf_tree.column(c_, width=w_, anchor="w")
        self.conf_tree.pack(fill="both", expand=True, padx=8, pady=8)

    def _update_cams(self, s):
        from PIL import ImageTk
        for nm, im in (s.get("frames") or {}).items():
            lb = self.cam_tiles.get(nm)
            if lb is not None:
                w = max(160, lb.winfo_width() - 4)
                h = max(120, lb.winfo_height() - 4)
                r = min(w / im.width, h / im.height)
                ph = ImageTk.PhotoImage(im.resize((int(im.width * r), int(im.height * r))))
                self.cam_imgs[nm] = ph  # keep a reference
                lb.config(image=ph, text="")
        conf = s.get("confirmations") or []
        if len(conf) != len(self.conf_tree.get_children()):
            self.conf_tree.delete(*self.conf_tree.get_children())
            for c in conf:
                self.conf_tree.insert("", "end", values=(f"V{c['victim']}", c["drone"].replace("Drone", "D"),
                                                         f"{c['t']:.0f}", f"{c['dist']:.1f}"))

    def _build_scenario(self, t):
        live = self.source is not None and hasattr(self.source, "request_scene")
        t.rowconfigure(2, weight=0)
        bar = tk.Frame(t, bg=PANEL, highlightbackground=BORDER, highlightthickness=1)
        bar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        tk.Label(bar, text="SCENARIO", bg=PANEL, fg=DIM, font=(FONT, 8, "bold")).pack(side="left", padx=(10, 8), pady=6)
        self.scn_btns = []
        for label, mode in (("Day", "day"), ("Night", "night"), ("Fog", "fog"), ("Reset", "reset")):
            b = tk.Button(bar, text=label, width=8, relief="flat", bg=PANEL2, fg=TEXT, font=F_BODY,
                          disabledforeground=FAINT, activebackground=BORDER, activeforeground=TEXT,
                          state="normal" if live else "disabled",
                          command=lambda m=mode: self._scene(m))
            b.pack(side="left", padx=3, pady=6)
            self.scn_btns.append(b)
        can_restart = live and hasattr(self.source, "request_restart")
        self.restart_btn = tk.Button(bar, text="Restart mission", width=14, relief="flat", bg=RED, fg="#10141a",
                                     font=(FONT, 10, "bold"), disabledforeground=FAINT, activebackground=BORDER,
                                     state="normal" if can_restart else "disabled", command=self._restart_mission)
        self.restart_btn.pack(side="right", padx=10, pady=6)
        if not can_restart:
            Tip(self.restart_btn, "Disabled in replay: restarting needs the live simulator and scripts/run_demo_mission.py.")
        if not live:
            Tip(bar, "Scenario buttons work only in LIVE AIRSIM mode (they set the sun and fog in the running "
                     "simulator). Disabled in replay.")
            for b in self.scn_btns:
                Tip(b, "Disabled in replay: needs a connected simulator (--live).")
        tk.Label(bar, text="Visual mode only: detection/search performance not evaluated in night/fog",
                 bg=PANEL, fg=AMBER, font=(FONT, 9, "bold")).pack(side="left", padx=14)

    def _restart_mission(self):
        from tkinter import messagebox
        if not messagebox.askokcancel("Restart mission", "Stop the current mission, reset the simulator and start "
                                      "again with the first run's seed?"):
            return
        try:
            self.source.request_restart()
            self._log("Restart requested (the mission script resets the simulator and flies again)")
        except Exception as e:  # never crash the dashboard
            self._log(f"Restart request failed: {type(e).__name__}: {e}")

    def _scene(self, mode):
        self.source.request_scene(mode)
        self._log(f"Scenario '{mode}' requested")
        if mode in ("night", "fog"):
            self._camera("both")   # show the simulated thermal view next to RGB where RGB is degraded

    def _camera(self, mode):
        if not hasattr(self.source, "set_camera"):
            return
        self.source.set_camera(mode)
        note = {"rgb": "RGB only", "thermal": "SIMULATED THERMAL (AirSim infrared, label-driven)",
                "both": "RGB | SIMULATED THERMAL (label-driven)"}[mode]
        self.cam_note.config(text=f"View: {note}. Visual only: not used by the mission; detection not evaluated.",
                             fg=AMBER if mode != "rgb" else DIM)
        self._log(f"Camera view: {mode}")

    def _log(self, msg, t=None):
        self.log.config(state="normal")
        self.log.insert("end", f"[{fnum(t, 0) if t is not None else '--'} s] ", "t")
        self.log.insert("end", msg + "\n")
        self.log.see("end")
        self.log.config(state="disabled")

    def _draw_map(self, c, w, h):
        s = self.latest
        side = min(w, h) - 8
        ox, oy = (w - side) / 2, (h - side) / 2
        c.create_rectangle(ox, oy, ox + side, oy + side, fill="#0f1319", outline=BORDER)
        pts = [(d["x"], d["y"]) for d in s["drones"].values()] + [(v[0], v[1]) for v in s["victims"]] if s else []
        ext = max(60.0, max([abs(v) for p in pts for v in p], default=0) * 1.15)
        ext = math.ceil(ext / 20) * 20
        sc = side / (2 * ext)

        def P(x, y):  # NED: x north (up), y east (right)
            return ox + side / 2 + y * sc, oy + side / 2 - x * sc
        for g in range(-int(ext), int(ext) + 1, 20):
            a, b = P(g, -ext), P(g, ext)
            c.create_line(*a, *b, fill="#1b222b")
            a, b = P(-ext, g), P(ext, g)
            c.create_line(*a, *b, fill="#1b222b")
            if g % 40 == 0:
                c.create_text(ox + 3, P(g, -ext)[1], text=f"{g}", fill=FAINT, font=(FONT, 7), anchor="w")
        c.create_text(ox + side - 4, oy + 8, text=f"scale ±{ext:g} m", fill=FAINT, font=(FONT, 8), anchor="e")
        if not s:
            c.create_text(w / 2, h / 2, text="waiting for telemetry …", fill=DIM, font=F_BODY)
            return
        for k, (vx, vy, ok) in enumerate(s["victims"]):
            x, y = P(vx, vy)
            col = GREEN if ok else RED
            c.create_oval(x - 6, y - 6, x + 6, y + 6, outline=col, width=2, fill=col if ok else "")
            c.create_text(x + 10, y, text=f"V{k + 1}", fill=col, font=F_SMALL, anchor="w")
        for n, d in s["drones"].items():
            tr = self.trails.get(n, [])
            if len(tr) > 1:
                c.create_line(*[v for p in tr for v in P(*p)], fill=BORDER, width=1)
            x, y = P(d["x"], d["y"])
            c.create_polygon(x, y - 7, x + 6, y + 5, x - 6, y + 5, fill=ACCENT, outline=TEXT)
            c.create_text(x + 9, y - 8, text=n.replace("Drone", "D"), fill=TEXT, font=F_SMALL, anchor="w")

    def _draw_spark(self, c, w, h):
        t = self.hist["t"]
        for j, (key, lab, col, top) in enumerate((("cov", "Coverage (est.) %", ACCENT, 100.0),
                                                  ("spd", "Mean speed m/s", GREEN, None))):
            y0, hh = 6 + j * (h / 2), h / 2 - 12
            c.create_text(4, y0 + 2, text=lab, fill=DIM, font=F_SMALL, anchor="nw")
            data = self.hist[key][-240:]
            if len(data) < 2:
                continue
            m = top or nice_max(max(data) or 1.0)
            xs = w - 150
            pts = [v for i, y in enumerate(data) for v in (140 + xs * i / (len(data) - 1),
                                                            y0 + hh - hh * min(y, m) / m)]
            c.create_line(*pts, fill=col, width=2)
            c.create_text(w - 2, y0 + 2, text=fnum(data[-1], 1), fill=col, font=F_H, anchor="ne")
        del t

    def _worker(self):
        while True:
            try:
                self.q.put(self.source.poll())
            except Exception as e:  # keep the UI alive, show the error
                self.q.put(e)
                time.sleep(2)
            time.sleep(0.25)

    def _tick(self):
        s = None
        try:
            while True:
                s = self.q.get_nowait()
                if isinstance(s, Exception):
                    self._log(f"telemetry error: {s}")
                    s = None
        except queue.Empty:
            pass
        if s:
            self._update(s)
        self.after(250, self._tick)

    def _update(self, s):
        if s.get("reset"):   # the mission restarted: drop the old trails and trends
            self.trails.clear()
            for k in self.hist:
                self.hist[k].clear()
        self.latest = s
        d = s["drones"]
        mins, secs = divmod(int(s["t"]), 60)
        self.kpi["t"].config(text=f"{mins:02d}:{secs:02d}")
        self.kpi["alive"].config(text=f"{len(d)}")
        self.kpi["cov"].config(text=f"{s['coverage']:.1f} %")
        found = sum(1 for v in s["victims"] if v[2])
        self.kpi["vic"].config(text=f"{found} / {len(s['victims'])}")
        self.kpi["col"].config(text=str(s["collisions"]), fg=RED if s["collisions"] else TEXT)
        self.tree.delete(*self.tree.get_children())
        for n, v in d.items():
            b = v["battery"]
            bt = "n/a" if b is None else f"{b:.0f} %" + (" (mod.)" if self.source.battery_kind == "modelled" else "")
            self.tree.insert("", "end", values=(n, f"{v['x']:.0f}, {v['y']:.0f}", f"{-v['z']:.0f}",
                                                f"{v['speed']:.1f}", bt, v["state"]))
            tr = self.trails.setdefault(n, [])
            tr.append((v["x"], v["y"]))
            del tr[:-200]
        self.hist["t"].append(s["t"])
        self.hist["cov"].append(s["coverage"])
        self.hist["spd"].append(sum(v["speed"] for v in d.values()) / max(1, len(d)))
        for e in s["events"]:
            self._log(e, s["t"])
        self.map.redraw()
        self.spark.redraw()
        self._update_cams(s)

    # ── tab 2: comparison ─────────────────────────────────────────────────────
    def _build_compare(self):
        t = self.tab_cmp
        t.columnconfigure(0, weight=3)
        t.columnconfigure(1, weight=2)
        t.rowconfigure(1, weight=1)
        bar = tk.Frame(t, bg=BG)
        bar.grid(row=0, column=0, columnspan=2, sticky="ew", pady=8)
        self.setup_var, self.metric_var = tk.StringVar(value="main"), tk.StringVar(value=METRICS[0][0])
        self.n_var = tk.IntVar(value=5)
        tk.Label(bar, text="Setup", bg=BG, fg=DIM, font=F_SMALL).pack(side="left")
        cb = ttk.Combobox(bar, state="readonly", width=28, values=[SETUPS[k] for k in SETUPS])
        cb.set(SETUPS["main"])
        cb.pack(side="left", padx=(6, 18))
        cb.bind("<<ComboboxSelected>>", lambda _e: (self.setup_var.set(list(SETUPS)[cb.current()]),
                                                    self._refresh_compare()))
        tk.Label(bar, text="Metric", bg=BG, fg=DIM, font=F_SMALL).pack(side="left")
        cm = ttk.Combobox(bar, state="readonly", width=28, values=[m[1] for m in METRICS])
        cm.set(METRICS[0][1])
        cm.pack(side="left", padx=(6, 18))
        cm.bind("<<ComboboxSelected>>", lambda _e: (self.metric_var.set(METRICS[cm.current()][0]),
                                                    self._refresh_compare()))
        tk.Label(bar, text="Table: swarm size", bg=BG, fg=DIM, font=F_SMALL).pack(side="left")
        for n in (3, 5, 10):
            tk.Radiobutton(bar, text=str(n), variable=self.n_var, value=n, bg=BG, fg=TEXT, selectcolor=PANEL2,
                           activebackground=BG, activeforeground=TEXT, font=F_BODY,
                           command=self._refresh_compare).pack(side="left", padx=4)
        cc = card(t, "Mean per method with 95 % CI  ·  FastEnv, seeds 9000-9029, 30 episodes per bar")
        cc.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.cmp_chart = Chart(cc, self._draw_cmp)
        self.cmp_chart.pack(fill="both", expand=True, padx=6, pady=6)
        rc = tk.Frame(t, bg=BG)
        rc.grid(row=1, column=1, sticky="nsew")
        rc.rowconfigure(1, weight=1)
        rc.columnconfigure(0, weight=1)
        tc = card(rc, "Time to all rescued vs tuned lawnmower  (paired Wilcoxon, Holm-adjusted)")
        tc.grid(row=0, column=0, sticky="ew")
        cols = ("m", "mean", "unf", "p", "v")
        self.cmp_tree = ttk.Treeview(tc, columns=cols, show="headings", height=7)
        for c_, w_, tt in (("m", 130, "Method"), ("mean", 92, "Mean ± CI (s)"), ("unf", 62, "Unfinished"),
                           ("p", 62, "p (Holm)"), ("v", 78, "vs lawnmower")):
            self.cmp_tree.heading(c_, text=tt)
            self.cmp_tree.column(c_, width=w_, anchor="w")
        self.cmp_tree.pack(fill="x", padx=8, pady=8)
        nc = card(rc, "Claims and caveats  (results/README.md, verbatim)")
        nc.grid(row=1, column=0, sticky="nsew", pady=(8, 0))
        txt = tk.Text(nc, bg=PANEL, fg=TEXT, font=(FONT, 9), bd=0, highlightthickness=0, wrap="word")
        txt.pack(fill="both", expand=True, padx=8, pady=8)
        txt.insert("1.0", self._readme_notes())
        txt.config(state="disabled")
        self._refresh_compare()

    @staticmethod
    def _readme_notes():
        p = ROOT / "results" / "README.md"
        if not p.exists():
            return "results/README.md not found."
        out, on = [], False
        for ln in p.read_text(encoding="utf-8").splitlines():
            if ln.startswith("## "):
                on = ln.startswith(("## What can be claimed", "## Caveats"))
                if on:
                    out.append(ln[3:].upper())
                continue
            if on and ln.strip():
                out.append(ln)
        return "\n".join(out) or "n/a"

    def _load(self, kind):
        s = self.setup_var.get()
        return read_csv(TABLES / f"fair_{s}_{kind}.csv")

    def _refresh_compare(self):
        self.cmp_chart.redraw()
        self.cmp_tree.delete(*self.cmp_tree.get_children())
        n = str(self.n_var.get())
        summ = {r["method"]: r for r in self._load("summary") if r["n_drones"] == n}
        tests = {r["method"]: r for r in self._load("tests") if r["n_drones"] == n}
        for m in METHODS:
            r = summ.get(m)
            if not r:
                continue
            mean = f"{fnum(r['time_to_all_rescued_s_mean'])} ± {fnum(r['time_to_all_rescued_s_ci95'])}"
            unf = f"{100 * float(r['all_rescued_censored_frac']):.0f} %" if r.get("all_rescued_censored_frac") else "n/a"
            ts = tests.get(m)
            if m == "lawnmower":
                p, v = "ref.", "reference"
            elif ts:
                ph = float(ts["wilcoxon_p_holm"])
                p = "<0.001" if ph < 0.001 else f"{ph:.3f}"
                v = ("faster" if float(ts["diff"]) < 0 else "slower") if ph < 0.05 else "n.s."
            else:
                p, v = "n/a", "n/a"
            self.cmp_tree.insert("", "end", values=(LABEL[m], mean, unf, p, v))

    def _draw_cmp(self, c, w, h):
        key, title, _ = next(m for m in METRICS if m[0] == self.metric_var.get())
        rows = self._load("summary")
        if not rows:
            c.create_text(w / 2, h / 2, text="table not found", fill=DIM)
            return
        vals = {}
        for r in rows:
            try:
                vals[(int(r["n_drones"]), r["method"])] = (float(r[f"{key}_mean"]), float(r[f"{key}_ci95"]))
            except (KeyError, ValueError):
                pass
        ymax = nice_max(max(m + ci for m, ci in vals.values()) * 1.05)
        xl, xt, pw, ph = axes(c, w, h, ymax, title, xb=58)
        gw = pw / 3
        bw = gw * 0.84 / len(METHODS)
        for gi, n in enumerate((3, 5, 10)):
            gx = xl + gi * gw + gw * 0.08
            c.create_text(xl + gi * gw + gw / 2, xt + ph + 14, text=f"{n} drones", fill=TEXT, font=F_BODY)
            for mi, m in enumerate(METHODS):
                if (n, m) not in vals:
                    continue
                mean, ci = vals[(n, m)]
                x0 = gx + mi * bw
                y1 = xt + ph - ph * mean / ymax
                c.create_rectangle(x0 + 1, y1, x0 + bw - 1, xt + ph, fill=COLOR[m], outline="")
                ya, yb = (xt + ph - ph * max(mean - ci, 0) / ymax, xt + ph - ph * (mean + ci) / ymax)
                xm = x0 + bw / 2
                c.create_line(xm, ya, xm, yb, fill=TEXT)
                c.create_line(xm - 3, yb, xm + 3, yb, fill=TEXT)
        lx, ly = xl, xt + ph + 32
        for m in METHODS:
            c.create_rectangle(lx, ly + 3, lx + 10, ly + 13, fill=COLOR[m], outline="")
            c.create_text(lx + 14, ly + 8, text=LABEL[m], fill=DIM, font=(FONT, 8), anchor="w")
            lx += 34 + 6.8 * len(LABEL[m])

    # ── tab 3: pilot ──────────────────────────────────────────────────────────
    def _build_pilot(self):
        t = self.tab_pilot
        t.columnconfigure(0, weight=1)
        t.columnconfigure(1, weight=1)
        t.rowconfigure(1, weight=1)
        rows = read_csv(PILOT / "summary.csv")
        verdict = {}
        if (PILOT / "verdict.json").exists():
            verdict = json.loads((PILOT / "verdict.json").read_text(encoding="utf-8"))
        tk.Label(t, text="TUNING SEEDS, GO / NO-GO ONLY: these are not evaluation results. "
                 "Received mode (no hidden information) at 3 / 5 / 10 drones, horizon 300 s.",
                 bg=BG, fg=AMBER, font=(FONT, 10, "bold"), anchor="w").grid(row=0, column=0, columnspan=2,
                                                                          sticky="ew", pady=8)
        self.pilot_rows = rows
        pc = card(t, "Mean time to all rescued (horizon-censored) per method, seconds")
        pc.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        self.pilot_chart = Chart(pc, self._draw_pilot)
        self.pilot_chart.pack(fill="both", expand=True, padx=6, pady=6)
        right = tk.Frame(t, bg=BG)
        right.grid(row=1, column=1, sticky="nsew")
        right.rowconfigure(0, weight=1)
        right.columnconfigure(0, weight=1)
        tc = card(right, "Pilot summary")
        tc.grid(row=0, column=0, sticky="nsew")
        cols = ("n", "m", "t", "s", "c", "u")
        tree = ttk.Treeview(tc, columns=cols, show="headings")
        for c_, w_, tt in (("n", 36, "N"), ("m", 90, "Method"), ("t", 70, "Time s"), ("s", 62, "Success"),
                           ("c", 68, "Collis."), ("u", 72, "Unfinished")):
            tree.heading(c_, text=tt)
            tree.column(c_, width=w_, anchor="w")
        for r in rows:
            tree.insert("", "end", values=(r["n_drones"], r["method"], fnum(r["horizon_time_s"]),
                                           fnum(r["rescue_success_rate"], 2), fnum(r["collisions"], 2),
                                           f"{100 * float(r['unfinished_frac']):.0f} %"))
        sb = ttk.Scrollbar(tc, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", pady=8, padx=(0, 6))
        tree.pack(fill="both", expand=True, padx=(8, 0), pady=8)
        vc = card(right, "Go / no-go rule and verdict")
        vc.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        lines = [f"Rule: {verdict.get('rule', 'n/a')}"]
        for m, v in verdict.get("by_method", {}).items():
            lines.append(f"{m}: {fnum(v['mean_horizon_time_s'])} s vs lawnmower {fnum(v['lawnmower'])} s, "
                         f"unfinished {100 * v['unfinished_frac']:.0f} %  ->  "
                         f"{'meets rule' if v['meets_rule'] else 'does NOT meet rule'}")
        lines.append(f"Recommendation recorded: {verdict.get('recommendation', 'n/a')}")
        tk.Label(vc, text="\n".join(lines), bg=PANEL, fg=TEXT, font=F_SMALL, justify="left", anchor="w",
                 wraplength=560).pack(fill="x", padx=10, pady=8)
        if not rows:
            tk.Label(t, text="outputs/eval/pilot/summary.csv not found", bg=BG, fg=RED).grid(row=2, column=0)

    def _draw_pilot(self, c, w, h):
        rows = self.pilot_rows
        pm = ["random", "star_sweep", "lawnmower", "greedy", "mha_a", "gnn_a"]
        col = dict(COLOR, mha_a=VIOLET, gnn_a=ACCENT)
        lab = {"mha_a": "MHA-PPO (a)", "gnn_a": "GNN-PPO (a)"}
        v = {(int(r["n_drones"]), r["method"]): float(r["horizon_time_s"]) for r in rows}
        if not v:
            return
        ymax = nice_max(max(v.values()) * 1.05)
        xl, xt, pw, ph = axes(c, w, h, ymax, "seconds", xb=58)
        gw = pw / 3
        bw = gw * 0.84 / len(pm)
        for gi, n in enumerate((3, 5, 10)):
            c.create_text(xl + gi * gw + gw / 2, xt + ph + 14, text=f"{n} drones", fill=TEXT, font=F_BODY)
            for mi, m in enumerate(pm):
                if (n, m) in v:
                    x0 = xl + gi * gw + gw * 0.08 + mi * bw
                    c.create_rectangle(x0 + 1, xt + ph - ph * v[(n, m)] / ymax, x0 + bw - 1, xt + ph,
                                       fill=col[m], outline="")
        lx = xl
        for m in pm:
            c.create_rectangle(lx, xt + ph + 35, lx + 10, xt + ph + 45, fill=col[m], outline="")
            c.create_text(lx + 14, xt + ph + 40, text=lab.get(m, LABEL.get(m, m)), fill=DIM, font=(FONT, 8),
                          anchor="w")
            lx += 34 + 6.8 * len(lab.get(m, LABEL.get(m, m)))

    # ── tab 4: modelled ───────────────────────────────────────────────────────
    def _build_model(self):
        from swarmsar.env import fast_env as fe
        t = self.tab_model
        t.columnconfigure(0, weight=1)
        t.columnconfigure(1, weight=1)
        t.rowconfigure(1, weight=1)
        tk.Label(t, text="MODELLED / SIMULATION PARAMETERS: curves are computed from the formulas and constants "
                 "in swarmsar/env/fast_env.py, not measured on hardware.",
                 bg=BG, fg=AMBER, font=(FONT, 10, "bold"), anchor="w").grid(row=0, column=0, columnspan=2,
                                                                          sticky="ew", pady=8)
        e = fe.EnergyConfig()

        def soc_curve(v):
            p = e.hover_w + e.payload_w + e.speed_w_per_ms * v
            pts = [(m, 100.0 - p * m / 60 / e.capacity_wh * 100) for m in range(0, 31)]
            return [q for q in pts if q[1] >= 0] + [(100 * e.capacity_wh / p * 60 / 100, 0.0)]
        cap = f"{e.capacity_wh:g} Wh pack, hover {e.hover_w:g} W + payload {e.payload_w:g} W + {e.speed_w_per_ms:g} W per m/s"
        bc = card(t, f"Battery state of charge vs flight time  (linear energy model; {cap})")
        bc.grid(row=1, column=0, sticky="nsew", padx=(0, 8))
        series = [(f"{v:g} m/s", col, soc_curve(v), None) for v, col in ((0, DIM), (8, GREEN), (15, ACCENT))]
        Chart(bc, lambda c, w, h: line_plot(c, w, h, series, 30, 100, "flight time (min)", "state of charge (%)")
              ).pack(fill="both", expand=True, padx=6, pady=6)
        sl, nr = fe._NOMINAL_RESIDUAL, fe.FastEnvConfig().acoustic_radius
        src = 10 ** (fe._VAD_SNR_DB / 10.0) * sl * nr ** 2
        snr = [(d, 10 * math.log10(src / (d * d) / sl)) for d in range(2, 121, 2)]
        ac = card(t, f"Audio detection SNR vs distance  (mean SNR, inverse-square; VAD needs {fe._VAD_SNR_DB:g} dB; "
                     f"radius {nr:g} m)")
        ac.grid(row=1, column=1, sticky="nsew")
        Chart(ac, lambda c, w, h: line_plot(c, w, h, [("mean SNR (modelled)", ACCENT, snr, None)], 120, 40,
                                            "distance to victim (m)", "SNR (dB)", hline=fe._VAD_SNR_DB,
                                            hline_label=f"VAD threshold {fe._VAD_SNR_DB:g} dB")
              ).pack(fill="both", expand=True, padx=6, pady=6)


def main():
    _dpi_aware()
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="connect to a running AirSim instead of replay")
    ap.add_argument("--drones", type=int, default=5, help="replay only")
    ap.add_argument("--confirm-radius", type=float, default=10.0, help="distance rule radius in metres")
    ap.add_argument("--fog-density", type=float, default=DEFAULT_FOG_DENSITY,
                    help="Fog button: density parameter 0..1 (uncalibrated, not a visibility in metres)")
    ap.add_argument("--gnn-checkpoint", default=None, help="GNN checkpoint for the FastEnv live tab")
    ap.add_argument("--no-source", action="store_true", help="static tabs only")
    a = ap.parse_args()
    src, err = None, ""
    if not a.no_source:
        if a.live:
            try:
                src = AirSimSource(radius=a.confirm_radius, fog_density=a.fog_density)
            except Exception as e:  # fall back visibly, never silently
                err = f"AirSim not reachable ({type(e).__name__}); showing replay"
        if src is None:
            src = ReplaySource(a.drones, a.confirm_radius)
    Dashboard(src, err, a.gnn_checkpoint).mainloop()


if __name__ == "__main__":
    main()
