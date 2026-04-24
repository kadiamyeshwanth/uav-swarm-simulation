"""
UAV Swarm Disaster Rescue — 3D Mission Control Dashboard
Run: python simulation/3d_airsim/run_3d_demo.py
Requires: Unreal Engine in Play mode first.
"""
import os, sys, traceback, time, math, threading, webbrowser
from collections import deque

# ── UTF-8 fix ──────────────────────────────────────────────────────────────────
for _s in (sys.stdout, sys.stderr):
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(encoding="utf-8", errors="replace")

# ── Inject global site-packages (fixes venv missing deps) ─────────────────────
for _sp in [
    r"C:\Users\kadia\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.11_qbz5n2kfra8p0\LocalCache\local-packages\Python311\site-packages",
    r"C:\Users\kadia\AppData\Roaming\Python\Python311\site-packages",
]:
    if os.path.isdir(_sp) and _sp not in sys.path:
        sys.path.insert(0, _sp)

# ── Project root ───────────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

# ── Project imports ────────────────────────────────────────────────────────────
try:
    from envs.disaster_env import DisasterEnv
    from models.unified_gnn_ppo_agent import UnifiedGNNPPOAgent
    import numpy as np
    import airsim
except ImportError as _e:
    print(f"[FATAL] {_e}")
    traceback.print_exc()
    sys.exit(1)

import tkinter as tk

# ══════════════════════════════════════════════════════════════════════════════
# THEME CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════
BG      = "#03090F"
PANEL   = "#060F1C"
BORDER  = "#0F2030"
CYAN    = "#00D4FF"
GREEN   = "#00FF9D"
AMBER   = "#FF9100"
RED     = "#FF3D5A"
PURPLE  = "#AA55FF"
DIM     = "#0F2030"
DIMTXT  = "#3A6A8A"
TEXT    = "#B8D8F0"
WHITE   = "#FFFFFF"
MAP_BG  = "#010810"

F_TITLE = ("Consolas", 15, "bold")
F_H2    = ("Consolas", 10, "bold")
F_BODY  = ("Consolas",  9)
F_SMALL = ("Consolas",  8)

STATE_MAP = {
    0.0: (CYAN,   "PATROL"),
    1.0: (AMBER,  "AUDIO LOCK"),
    2.0: (GREEN,  "VIS VERIFY"),
    3.0: (RED,    "RTB"),
}
DRONE_COLS = [CYAN, "#00AAFF", "#55DDFF", "#00FFCC", "#00FF66"]
MAP_RANGE  = 160   # metres each side of origin

# ══════════════════════════════════════════════════════════════════════════════
# PURE WIDGET FACTORIES  (no class subclassing of any tk widget)
# ══════════════════════════════════════════════════════════════════════════════

def _fill_bar(parent, width=70, height=9, initial_col=GREEN):
    """Horizontal fill bar via nested tk.Frame + place().
    Returns (outer_frame, set_fn(fraction 0..1))."""
    outer = tk.Frame(parent, bg=BORDER, width=width, height=height)
    outer.pack_propagate(False)
    inner = tk.Frame(outer, bg=initial_col)
    inner.place(x=0, y=0, width=width, height=height)

    def _set(frac):
        frac = max(0.0, min(1.0, frac))
        col  = GREEN if frac > 0.4 else (AMBER if frac > 0.2 else RED)
        inner.config(bg=col)
        inner.place(x=0, y=0, width=int(width * frac), height=height)

    return outer, _set


def _sparkline(parent, width=200, height=38, colour=CYAN):
    """Plain tk.Canvas sparkline. Returns (widget, push_fn)."""
    c    = tk.Canvas(parent, width=width, height=height,
                     bg=PANEL, highlightthickness=0)
    data = deque(maxlen=100)
    st   = {"line": None, "ready": False}
    c.after_idle(lambda: st.update(ready=True))

    def push(val):
        data.append(float(val))
        if not st["ready"] or len(data) < 2:
            return
        mn, mx = min(data), max(data)
        rng    = (mx - mn) or 1.0
        pts    = []
        n      = len(data)
        for i, v in enumerate(data):
            pts += [int(i / (n - 1) * width),
                    int((1 - (v - mn) / rng) * (height - 4)) + 2]
        if len(pts) < 4:
            return
        if st["line"]:
            c.coords(st["line"], *pts)
        else:
            st["line"] = c.create_line(*pts, fill=colour, width=2, smooth=True)

    return c, push


def _card(parent, **kw):
    """Dark panel frame with border."""
    return tk.Frame(parent, bg=PANEL,
                    highlightbackground=BORDER, highlightthickness=1, **kw)


def _hdr(parent, text, colour=CYAN):
    f = tk.Frame(parent, bg=PANEL)
    f.pack(fill=tk.X, padx=6, pady=(5, 2))
    tk.Frame(f, bg=colour, width=3).pack(side=tk.LEFT, fill=tk.Y, padx=(0, 5))
    tk.Label(f, text=text, bg=PANEL, fg=colour, font=F_H2).pack(side=tk.LEFT)


def _lbl(parent, text, fg=TEXT, font=F_BODY, **kw):
    return tk.Label(parent, text=text, bg=PANEL, fg=fg, font=font, **kw)


def _btn(parent, text, cmd, bg=PANEL, fg=WHITE, state=tk.NORMAL):
    return tk.Button(parent, text=text, command=cmd,
                     bg=bg, fg=fg, font=("Consolas", 10, "bold"),
                     relief=tk.FLAT, cursor="hand2",
                     padx=14, pady=7,
                     activebackground=bg, activeforeground=fg,
                     highlightthickness=0, state=state)


def _log_box(parent, height=5, fg=TEXT):
    """Scrollable log text widget. Returns write_fn."""
    f   = tk.Frame(parent, bg=PANEL)
    f.pack(fill=tk.BOTH, expand=True)
    txt = tk.Text(f, height=height, bg=BG, fg=fg, font=F_SMALL,
                  bd=0, padx=6, pady=4, state=tk.DISABLED,
                  wrap=tk.WORD)
    sb  = tk.Scrollbar(f, command=txt.yview, bg=PANEL, width=8)
    txt.configure(yscrollcommand=sb.set)
    sb.pack(side=tk.RIGHT, fill=tk.Y)
    txt.pack(fill=tk.BOTH, expand=True)

    def write(msg):
        txt.config(state=tk.NORMAL)
        txt.insert(tk.END, msg + "\n")
        txt.see(tk.END)
        txt.config(state=tk.DISABLED)

    return write


def _stat_tile(parent, label, colour=CYAN):
    """Small metric tile. Returns set_fn(text, colour=None)."""
    f = tk.Frame(parent, bg=PANEL, padx=10, pady=3)
    f.pack(side=tk.LEFT, padx=2)
    tk.Label(f, text=label, bg=PANEL, fg=DIMTXT, font=F_SMALL).pack()
    v = tk.Label(f, text="--", bg=PANEL, fg=colour,
                 font=("Consolas", 14, "bold"))
    v.pack()

    def _set(text, col=None):
        v.config(text=str(text))
        if col:
            v.config(fg=col)

    return _set


# ══════════════════════════════════════════════════════════════════════════════
# DRONE ROW  (pure factory, no subclassing)
# ══════════════════════════════════════════════════════════════════════════════
def _drone_row(parent, name, dot_col):
    row = tk.Frame(parent, bg=PANEL)
    row.pack(fill=tk.X, padx=4, pady=1)

    tk.Label(row, text="●", bg=PANEL, fg=dot_col,
             font=("Consolas", 9), width=2).pack(side=tk.LEFT, padx=(4, 0))
    tk.Label(row, text=name, bg=PANEL, fg=WHITE, font=F_H2,
             width=7, anchor="w").pack(side=tk.LEFT)

    state_lbl = tk.Label(row, text="PATROL",
                          bg=BORDER, fg=CYAN, font=F_SMALL,
                          width=11, anchor="center", padx=2, pady=1)
    state_lbl.pack(side=tk.LEFT, padx=2)

    bat_outer, bat_set = _fill_bar(row, width=68, height=8)
    bat_outer.pack(side=tk.LEFT, padx=(4, 2))
    bat_lbl = tk.Label(row, text="100%", bg=PANEL, fg=GREEN,
                        font=F_SMALL, width=4)
    bat_lbl.pack(side=tk.LEFT)

    tk.Label(row, text="D:", bg=PANEL, fg=DIMTXT,
             font=F_SMALL).pack(side=tk.LEFT, padx=(6, 1))
    dist_lbl = tk.Label(row, text=" --m", bg=PANEL, fg=TEXT,
                         font=F_SMALL, width=6)
    dist_lbl.pack(side=tk.LEFT)

    tk.Label(row, text="DoA:", bg=PANEL, fg=DIMTXT,
             font=F_SMALL).pack(side=tk.LEFT, padx=(4, 1))
    doa_lbl = tk.Label(row, text=" --°", bg=PANEL, fg=PURPLE,
                        font=F_SMALL, width=6)
    doa_lbl.pack(side=tk.LEFT)

    pos_lbl = tk.Label(row, text="(---,---)", bg=PANEL, fg=DIMTXT,
                        font=F_SMALL, width=11)
    pos_lbl.pack(side=tk.LEFT, padx=(4, 0))

    tk.Frame(parent, bg=BORDER, height=1).pack(fill=tk.X, padx=4)

    def update(pos, battery, state, dist, doa_deg=0.0):
        col, label = STATE_MAP.get(state, (DIMTXT, "?"))
        state_lbl.config(text=label, fg=col)
        f = max(0.0, min(1.0, battery / 100.0))
        bat_set(f)
        bat_lbl.config(text=f"{battery:.0f}%",
                       fg=GREEN if f > 0.4 else (AMBER if f > 0.2 else RED))
        dist_lbl.config(text=f"{dist:4.0f}m" if dist < 9000 else " --m")
        doa_lbl.config(text=f"{doa_deg:5.1f}°")
        pos_lbl.config(text=f"({pos[0]:4.0f},{pos[1]:4.0f})")

    return update


# ══════════════════════════════════════════════════════════════════════════════
# TACTICAL MAP  (plain tk.Canvas, no subclassing, deferred draw)
# ══════════════════════════════════════════════════════════════════════════════
def _tactical_map(parent, size=450):
    c      = tk.Canvas(parent, width=size, height=size,
                       bg=MAP_BG, highlightthickness=0)
    scale  = size / (2 * MAP_RANGE)
    cx = cy = size // 2
    st     = {"ready": False}
    d_hdl  = {}    # drone handles  {name: (oval, label, ray)}
    v_hdl  = []    # victim handles
    l_hdl  = []    # link handles

    def _w2p(x, y):
        return int(cx + x * scale), int(cy - y * scale)

    def _init():
        st["ready"] = True
        # Grid
        step = int(40 * scale)
        for i in range(0, size + 1, step):
            c.create_line(i, 0, i, size, fill="#080E1A", width=1)
            c.create_line(0, i, size, i, fill="#080E1A", width=1)
        # Range rings
        for r_m, dash in [(50, (3,5)), (100, (4,6)), (150, (2,4))]:
            r_px = int(r_m * scale)
            c.create_oval(cx-r_px, cy-r_px, cx+r_px, cy+r_px,
                          outline="#0A1E2E", dash=dash, width=1)
            c.create_text(cx + r_px + 2, cy, text=f"{r_m}m",
                          fill="#0A1E2E", font=F_SMALL, anchor="w")
        # Origin
        c.create_line(cx-6, cy, cx+6, cy, fill=DIMTXT, width=1)
        c.create_line(cx, cy-6, cx, cy+6, fill=DIMTXT, width=1)
        # Legend
        for j, (t, col) in enumerate([
            ("● Patrol",     CYAN),
            ("● Audio Lock", AMBER),
            ("● Vis Verify", GREEN),
            ("✕ Victim",     RED),
            ("-- GNN Link",  PURPLE),
        ]):
            c.create_text(6, 6 + j * 13, text=t, fill=col,
                          font=F_SMALL, anchor="w")
        c.create_text(size - 4, 4,
                      text=f"TACTICAL MAP  {MAP_RANGE*2}x{MAP_RANGE*2}m",
                      fill=DIMTXT, font=F_SMALL, anchor="ne")

    def update(drone_data, victims, rescued_set):
        if not st["ready"]:
            return

        # GNN links
        for h in l_hdl:
            c.delete(h)
        l_hdl.clear()
        positions = [(d[0], d[1][:2]) for d in drone_data]
        for i, (n1, p1) in enumerate(positions):
            for _, p2 in positions[i+1:]:
                if math.hypot(p1[0]-p2[0], p1[1]-p2[1]) < 300:
                    x1, y1 = _w2p(p1[0], p1[1])
                    x2, y2 = _w2p(p2[0], p2[1])
                    h = c.create_line(x1, y1, x2, y2,
                                      fill=PURPLE, width=1, dash=(3, 5))
                    l_hdl.append(h)

        # Drones
        for name, pos, state_v, doa, dcol in drone_data:
            col, _ = STATE_MAP.get(state_v, (DIMTXT, ""))
            px, py = _w2p(pos[0], pos[1])
            r = 5
            if name not in d_hdl:
                ray = c.create_line(px, py, px, py,
                                    fill=AMBER, width=1, dash=(2, 4))
                dot = c.create_oval(px-r, py-r, px+r, py+r,
                                    fill=col, outline=WHITE, width=1)
                lbl = c.create_text(px, py-12, text=name[-1],
                                    fill=dcol, font=("Consolas", 7, "bold"))
                d_hdl[name] = (dot, lbl, ray)
            else:
                dot, lbl, ray = d_hdl[name]
                c.coords(dot, px-r, py-r, px+r, py+r)
                c.itemconfig(dot, fill=col)
                c.coords(lbl, px, py-12)
                if state_v == 1.0:
                    rlen = 30
                    rx = px + int(rlen * math.cos(math.radians(doa)))
                    ry = py - int(rlen * math.sin(math.radians(doa)))
                    c.coords(ray, px, py, rx, ry)
                else:
                    c.coords(ray, px, py, px, py)

        # Victims
        for h in v_hdl:
            c.delete(h)
        v_hdl.clear()
        for i, (vx, vy) in enumerate(victims):
            px, py = _w2p(vx, vy)
            col = GREEN if i in rescued_set else RED
            r   = 7
            v_hdl.extend([
                c.create_line(px-r, py-r, px+r, py+r, fill=col, width=2),
                c.create_line(px+r, py-r, px-r, py+r, fill=col, width=2),
                c.create_oval(px-r, py-r, px+r, py+r, outline=col, width=1),
                c.create_text(px, py+14,
                              text="RESCUED" if i in rescued_set else f"V{i+1}",
                              fill=col, font=F_SMALL),
            ])

    c.after_idle(_init)
    return c, update


# ══════════════════════════════════════════════════════════════════════════════
# MAIN APPLICATION  (only this class subclasses tk.Tk)
# ══════════════════════════════════════════════════════════════════════════════
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("UAV SWARM SAR  |  GNN-PPO · AUDIO-VISUAL · DISASTER RESCUE")
        self.geometry("1420x860")
        self.minsize(1200, 750)
        self.configure(bg=BG)
        self.eval("tk::PlaceWindow . center")

        self._env   = None
        self._agent = None
        self._run   = False
        self._thr   = None
        self._pst   = {}   # previous drone states

        self._build()
        self.after(500, self._ping)

    # ── BUILD ──────────────────────────────────────────────────────────────────
    def _build(self):

        # ── TOP BAR ───────────────────────────────────────────────────────────
        top = tk.Frame(self, bg=BG)
        top.pack(fill=tk.X, padx=12, pady=(10, 0))

        tk.Label(top, text="UAV SWARM SAR",
                 font=F_TITLE, bg=BG, fg=CYAN).pack(side=tk.LEFT)
        for t in ["GNN-PPO", "AUDIO-VISUAL", "DISASTER RESCUE"]:
            tk.Label(top, text=f"  {t}  ", font=F_SMALL,
                     bg=BG, fg=DIMTXT).pack(side=tk.LEFT)

        self._conn     = tk.Label(top, text=" OFFLINE ", font=F_H2,
                                  bg=AMBER, fg=BG, padx=6, pady=2)
        self._conn.pack(side=tk.RIGHT, padx=4)
        self._resc_lbl = tk.Label(top, text="0 RESCUES",
                                   font=F_H2, bg=BG, fg=GREEN)
        self._resc_lbl.pack(side=tk.RIGHT, padx=8)
        self._cov_lbl  = tk.Label(top, text="0.0% COV",
                                   font=F_H2, bg=BG, fg=CYAN)
        self._cov_lbl.pack(side=tk.RIGHT, padx=8)
        self._step_lbl = tk.Label(top, text="STEP 0",
                                   font=F_H2, bg=BG, fg=TEXT)
        self._step_lbl.pack(side=tk.RIGHT, padx=8)

        tk.Frame(self, bg=CYAN, height=1).pack(fill=tk.X, padx=12, pady=(4, 0))

        # ── BODY (3 columns) ──────────────────────────────────────────────────
        body = tk.Frame(self, bg=BG)
        body.pack(fill=tk.BOTH, expand=True, padx=12, pady=6)

        left  = tk.Frame(body, bg=BG, width=278)
        mid   = tk.Frame(body, bg=BG)
        right = tk.Frame(body, bg=BG, width=268)

        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)
        right.pack(side=tk.RIGHT, fill=tk.Y)
        right.pack_propagate(False)
        mid.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=6)

        # ── LEFT: Swarm status ────────────────────────────────────────────────
        sw = _card(left)
        sw.pack(fill=tk.X, pady=(0, 5))
        _hdr(sw, "SWARM STATUS", CYAN)
        self._drone_upd = {}
        for i, dn in enumerate(["Drone1","Drone2","Drone3","Drone4","Drone5"]):
            self._drone_upd[dn] = _drone_row(sw, dn, DRONE_COLS[i])

        # ── LEFT: Audio pipeline ──────────────────────────────────────────────
        ap = _card(left)
        ap.pack(fill=tk.X, pady=(0, 5))
        _hdr(ap, "AUDIO PIPELINE", PURPLE)

        gf = tk.Frame(ap, bg=PANEL)
        gf.pack(fill=tk.X, padx=8, pady=2)
        _lbl(gf, "GHDSS NOISE SUPPRESSION", fg=DIMTXT, font=F_SMALL).pack(anchor="w")
        self._ghdss_lbl = _lbl(gf, "-- dB", fg=GREEN, font=F_H2)
        self._ghdss_lbl.pack(anchor="w")

        mf = tk.Frame(ap, bg=PANEL)
        mf.pack(fill=tk.X, padx=8, pady=2)
        _lbl(mf, "MUSIC DoA ESTIMATION", fg=DIMTXT, font=F_SMALL).pack(anchor="w")
        df = tk.Frame(mf, bg=PANEL)
        df.pack(fill=tk.X)
        self._doa_lbl = _lbl(df, "--°", fg=CYAN, font=F_H2)
        self._doa_lbl.pack(side=tk.LEFT)
        self._snr_lbl = _lbl(df, "  SNR: -- dB", fg=DIMTXT, font=F_SMALL)
        self._snr_lbl.pack(side=tk.LEFT, pady=(4, 0))

        vf = tk.Frame(ap, bg=PANEL)
        vf.pack(fill=tk.X, padx=8, pady=(2, 6))
        _lbl(vf, "VAD STATUS", fg=DIMTXT, font=F_SMALL).pack(anchor="w")
        self._vad_lbl  = _lbl(vf, "AWAITING SIGNAL", fg=DIMTXT, font=F_H2)
        self._vad_lbl.pack(anchor="w")
        self._conf_lbl = _lbl(vf, "Confidence: --", fg=PURPLE, font=F_SMALL)
        self._conf_lbl.pack(anchor="w")

        # ── LEFT: Mission stats ───────────────────────────────────────────────
        ms = _card(left)
        ms.pack(fill=tk.X, pady=(0, 5))
        _hdr(ms, "MISSION STATS", GREEN)
        tr = tk.Frame(ms, bg=PANEL)
        tr.pack(fill=tk.X, padx=6, pady=4)
        self._tiles = {
            "RESCUES":  _stat_tile(tr, "RESCUES",  GREEN),
            "AVG BAT":  _stat_tile(tr, "AVG BAT",  GREEN),
            "COVERAGE": _stat_tile(tr, "COVERAGE", CYAN),
            "GNN EDGES":_stat_tile(tr, "GNN EDGES",PURPLE),
        }
        pw = tk.Frame(ms, bg=PANEL)
        pw.pack(fill=tk.X, padx=8, pady=(0, 6))
        _lbl(pw, "RESCUE PROGRESS", fg=DIMTXT, font=F_SMALL).pack(anchor="w")
        prog_outer, self._set_prog = _fill_bar(pw, width=240, height=11,
                                                initial_col=GREEN)
        prog_outer.pack(fill=tk.X, pady=2)

        # ── CENTRE: Tactical map ──────────────────────────────────────────────
        mc = _card(mid)
        mc.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        _hdr(mc, f"TACTICAL SWARM MAP  —  {MAP_RANGE*2}x{MAP_RANGE*2} M", CYAN)
        mf2 = tk.Frame(mc, bg=MAP_BG)
        mf2.pack(fill=tk.BOTH, expand=True, padx=4, pady=(0, 4))
        tac_c, self._map_upd = _tactical_map(mf2, size=450)
        tac_c.pack(expand=True)

        # ── CENTRE BOTTOM: sparklines ─────────────────────────────────────────
        cb = tk.Frame(mid, bg=BG)
        cb.pack(fill=tk.X)
        for label, colour, attr in [
            ("COVERAGE %",   CYAN,   "_sp_cov"),
            ("AVG BATTERY",  GREEN,  "_sp_bat"),
            ("AVG SNR dB",   PURPLE, "_sp_snr"),
        ]:
            sf = _card(cb)
            sf.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)
            _hdr(sf, label, colour)
            sc, push = _sparkline(sf, width=130, height=36, colour=colour)
            sc.pack(padx=6, pady=(0, 4))
            setattr(self, attr, push)

        # ── RIGHT: Mission pipeline ───────────────────────────────────────────
        mp = _card(right)
        mp.pack(fill=tk.X, pady=(0, 5))
        _hdr(mp, "MISSION PIPELINE", CYAN)
        for num, title, desc in [
            ("STAGE 1", "Energy-Efficient Patrol",
             "GNN-PPO navigation + area coverage\nmicrophone array always active"),
            ("STAGE 2", "Audio Event Trigger",
             "GHDSS suppression · MUSIC DoA\nVAD flag raised"),
            ("STAGE 3", "Trajectory Re-Planning",
             "GNN re-routes toward survivor DoA\nbattery-aware task delegation"),
            ("STAGE 4", "Visual Verification",
             "YOLO gimbal scan · conf >90%\naudio+visual fusion"),
            ("STAGE 5", "Authorised Alert",
             "GPS locked · rescue package sent\nswarm notified via GNN"),
        ]:
            sf2 = tk.Frame(mp, bg=PANEL, padx=8, pady=3)
            sf2.pack(fill=tk.X)
            _lbl(sf2, num,   fg=DIMTXT, font=F_SMALL).pack(anchor="w")
            _lbl(sf2, title, fg=CYAN,   font=F_H2).pack(anchor="w")
            _lbl(sf2, desc,  fg=TEXT,   font=F_SMALL).pack(anchor="w")
            tk.Frame(mp, bg=BORDER, height=1).pack(fill=tk.X, padx=6)

        # ── RIGHT: Mission log ────────────────────────────────────────────────
        ml = _card(right)
        ml.pack(fill=tk.BOTH, expand=True, pady=(0, 5))
        _hdr(ml, "MISSION LOG", DIMTXT)
        self._mlog = _log_box(ml, height=10)

        # ── RIGHT: GNN Comm hub ───────────────────────────────────────────────
        gc = _card(right)
        gc.pack(fill=tk.BOTH, expand=True)
        _hdr(gc, "GNN COMM HUB", PURPLE)
        self._clog = _log_box(gc, height=8, fg=PURPLE)

        # ── BOTTOM: Controls ──────────────────────────────────────────────────
        bot = tk.Frame(self, bg=BG)
        bot.pack(fill=tk.X, padx=12, pady=(0, 10))
        tk.Frame(bot, bg=BORDER, height=1).pack(fill=tk.X, pady=(0, 6))

        self._launch = _btn(bot, "  LAUNCH MISSION  ",
                            self._start, GREEN, "#000000", tk.DISABLED)
        self._launch.pack(side=tk.LEFT, padx=(0, 6))

        self._abort = _btn(bot, "  ABORT  ",
                           self._stop, RED, WHITE, tk.DISABLED)
        self._abort.pack(side=tk.LEFT, padx=(0, 6))

        _btn(bot, "  VIEW RESEARCH ANALYSIS  ",
             self._analysis, PURPLE, WHITE).pack(side=tk.LEFT, padx=(0, 6))

        _btn(bot, "  RETRY CONNECTION  ",
             self._ping, PANEL, CYAN).pack(side=tk.RIGHT)

    # ── HELPERS ───────────────────────────────────────────────────────────────
    def _slog(self, msg):
        self._mlog(f"[SYS] {msg}")

    def _comm(self, msg):
        self._clog(msg)

    def _ping(self):
        self._slog("Pinging AirSim on 127.0.0.1 ...")
        try:
            airsim.MultirotorClient().ping()
            self._conn.config(text=" CONNECTED ", bg=GREEN, fg=BG)
            self._launch.config(state=tk.NORMAL)
            self._slog("AirSim connected.")
        except Exception:
            self._conn.config(text=" OFFLINE ", bg=RED, fg=WHITE)
            self._slog("Not reachable — start Unreal Engine in Play mode.")
            self.after(4000, self._ping)

    def _start(self):
        if self._run:
            return
        self._run = True
        self._pst.clear()
        self._launch.config(state=tk.DISABLED)
        self._abort.config(state=tk.NORMAL)
        self._conn.config(text=" RUNNING ", bg=GREEN, fg=BG)
        self._slog("--- MISSION STARTED ---")
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()

    def _stop(self):
        self._run = False
        self._conn.config(text=" PAUSED ", bg=AMBER, fg=BG)
        self._slog("--- ABORTED ---")
        self._launch.config(state=tk.NORMAL, text="  RELAUNCH  ")
        self._abort.config(state=tk.DISABLED)

    def _analysis(self):
        p = os.path.join(_ROOT, "simulation", "2d_web",
                         "templates", "analysis.html")
        if os.path.exists(p):
            webbrowser.open("file:///" + p.replace(os.sep, "/"))
            self._slog("Opened Research Analysis in browser.")
        else:
            self._slog(f"ERROR: analysis.html not found at {p}")

    # ── MISSION LOOP (background thread) ─────────────────────────────────────
    def _loop(self):
        try:
            self._slog("Initializing DisasterEnv ...")
            self._env = DisasterEnv()

            self._slog("Loading GNN-PPO agent (CPU mode) ...")
            self._agent = UnifiedGNNPPOAgent(
                num_drones=5, obs_dim=24, act_dim=3,
                gnn_hidden=64, gnn_heads=4,
                communication_range=300.0, device="cpu"
            )
            self._agent.actor.eval()
            self._agent.gnn_comm.eval()

            self._slog("Resetting — drones taking off ...")
            obs = self._env.reset()
            self._slog(f"Airborne. {len(self._env.victims)} victims "
                       f"in {MAP_RANGE*2}m zone.")
            self._comm("[INIT] GNN graph ready.  Comm range: 300m")

            for _ in range(self._env.max_steps):
                if not self._run:
                    break

                obs_l = [obs[d] for d in self._env.drone_ids]
                pos_a = np.array([self._env._positions[d]
                                  for d in self._env.drone_ids])
                rfl   = np.array([1.0 if self._env.search_states[d] > 0 else 0.0
                                  for d in self._env.drone_ids])

                acts, _, aux = self._agent.select_action(
                    obs_list=obs_l, positions=pos_a, rescue_flags=rfl)

                act_d = {d: (acts[i] if isinstance(acts, np.ndarray) else acts)
                         for i, d in enumerate(self._env.drone_ids)}

                obs, _, _, infos = self._env.step(act_d)

                act_v = [(vx, vy) for i, (vx, vy) in enumerate(self._env.victims)
                         if i not in self._env.rescued_indices]

                total_bat   = 0.0
                drone_data  = []

                for idx, drone in enumerate(self._env.drone_ids):
                    try:
                        pos   = self._env._positions[drone]
                        bat   = self._env.batteries[drone]
                        state = self._env.search_states[drone]
                        # doa_angles may not exist — get safely from audio telemetry
                        _doa_map = getattr(self._env, "doa_angles", {})
                        doa_d = math.degrees(_doa_map.get(drone, 0.0))
                        total_bat += bat
                        dv = min((math.hypot(pos[0]-vx, pos[1]-vy)
                                  for vx, vy in act_v), default=9999.0)

                        self._drone_upd[drone](
                            pos=pos, battery=bat, state=state,
                            dist=dv, doa_deg=doa_d)
                        drone_data.append(
                            (drone, pos, state, doa_d, DRONE_COLS[idx]))

                        # Comm log on state transitions
                        if state != self._pst.get(drone, -1):
                            col, label = STATE_MAP.get(state, (DIMTXT, "?"))
                            self._slog(
                                f"[{drone}] -> {label}  "
                                f"({pos[0]:.0f},{pos[1]:.0f})  "
                                f"dist={dv:.0f}m")
                            if state == 1.0:
                                self._comm(
                                    f"[{drone}->SWARM]  ACOUSTIC LOCK "
                                    f"@ ({pos[0]:.0f},{pos[1]:.0f})  "
                                    f"DoA={doa_d:.1f}  "
                                    f"| Broadcasting GNN embedding")
                            elif state == 2.0:
                                self._comm(
                                    f"[{drone}->SWARM]  VISUAL VERIFY  "
                                    f"| Requesting neighbour coverage  "
                                    f"| Bat={bat:.0f}%")
                            self._pst[drone] = state
                    except Exception as _de:
                        self._slog(f"[WARN] {drone} telemetry error: {_de}")
                        continue


                # Tactical map update
                self._map_upd(
                    drone_data=drone_data,
                    victims=self._env.victims,
                    rescued_set=set(self._env.rescued_indices))

                # Stats
                rescued = len(self._env.rescued_indices)
                avg_bat = total_bat / 5.0
                cov     = (float(np.sum(self._env.coverage_map))
                           / (self._env.grid_size ** 2) * 100.0)

                self._tiles["RESCUES"](
                    f"{rescued}/3", GREEN if rescued > 0 else CYAN)
                self._tiles["AVG BAT"](
                    f"{avg_bat:.0f}%",
                    GREEN if avg_bat > 40 else (AMBER if avg_bat > 20 else RED))
                self._tiles["COVERAGE"](f"{cov:.1f}%")

                try:
                    ei = aux["graph"][1]
                    ne = ei.shape[1] // 2 if ei is not None else 0
                except Exception:
                    ne = 0
                self._tiles["GNN EDGES"](str(ne))

                self._set_prog(rescued / 3.0)
                self._step_lbl.config(text=f"STEP {self._env.current_step}")
                self._cov_lbl.config(text=f"{cov:.1f}% COV")
                self._resc_lbl.config(text=f"{rescued} RESCUES")
                self._sp_cov(cov)
                self._sp_bat(avg_bat)

                # Audio telemetry
                try:
                    aud  = self._env.audio_sim.get_telemetry()
                    g    = aud.get("ghdss_db", 0)
                    da   = aud.get("doa_deg", 0)
                    vad  = aud.get("vad", False)
                    snr  = aud.get("snr_db", -99)
                    conf = aud.get("confidence", 0)
                    self._ghdss_lbl.config(
                        text=f"{g:+.1f} dB suppression",
                        fg=GREEN if g > 8 else AMBER)
                    self._doa_lbl.config(text=f"{da:.1f}°  bearing")
                    self._snr_lbl.config(text=f"  SNR: {snr:.1f} dB")
                    self._vad_lbl.config(
                        text="VOICE DETECTED" if vad else "NO SIGNAL",
                        fg=GREEN if vad else DIMTXT)
                    self._conf_lbl.config(
                        text=f"Confidence: {conf:.3f}")
                    self._sp_snr(snr)
                except Exception:
                    pass

                # Rescue events
                for drone, info in infos.items():
                    if isinstance(info, dict) and info.get("rescue"):
                        xy = info.get("survivor_xy", "?")
                        self._slog(f"[{drone}] RESCUE CONFIRMED at {xy}")
                        self._comm(
                            f"[{drone}->BASE]  RESCUE COMPLETE  "
                            f"| Evidence package transmitted  "
                            f"| Re-distributing swarm tasks")

                if rescued >= 3:
                    self._slog("=== MISSION SUCCESS: ALL 3 VICTIMS RESCUED ===")
                    self._comm("[BASE->SWARM]  ALL SECURED.  RTB.")
                    self._conn.config(text=" COMPLETE ", bg="#004422", fg=GREEN)
                    break

                time.sleep(0.06)

            self._slog("Mission loop ended.")

        except Exception as exc:
            self._slog(f"CRITICAL ERROR: {exc}")
            traceback.print_exc()

        finally:
            self._run = False
            self._launch.config(state=tk.NORMAL, text="  RELAUNCH MISSION  ")
            self._abort.config(state=tk.DISABLED)


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    App().mainloop()
