"""'FastEnv live' tab: the real FastEnv (received mode, configs/pilot_received.yaml, 5 drones) run
side by side for the trained GNN policy, the tuned lawnmower and the star sweep on the SAME
tuning seed (5000-5029 only). Simulation, not Unreal; policy inference runs on CPU torch.

Everything shown is read from the env objects as they step; nothing here is invented.
Ground truth (victim positions) is only drawn on the map; no method sees it through this module.
"""
from __future__ import annotations

import random
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import yaml

from swarmsar.ui.demo_dashboard import (
    ACCENT,
    AMBER,
    BG,
    BORDER,
    DIM,
    F_BODY,
    F_H,
    F_SMALL,
    FAINT,
    FONT,
    GREEN,
    PANEL,
    PANEL2,
    Chart,
    line_plot,
    nice_max,
    RED,
    TEXT,
    card,
)

ROOT = Path(__file__).resolve().parents[2]
SEEDS = list(range(5000, 5030))  # tuning seeds only; 9000-9029 and 11000-11029 are never used here
DEFAULT_CKPT = ROOT / "outputs" / "train" / "pilot_gnn_a_s0" / "final.pt"
TITLE = "FastEnv simulation (point-mass, trained checkpoints)"
HORIZON_NOTE = "unfinished at horizon"


class Engine:
    """Steps three envs in lockstep in a background thread and publishes the latest snapshot."""

    def __init__(self, ckpt: Path, n_drones: int = 5):
        self.ckpt, self.n = Path(ckpt), n_drones
        self.speed, self.paused, self.stop = 4.0, True, False
        self.lock = threading.Lock()
        self.snap = None
        self.seed = None
        self.pending_seed = None
        self.status = "idle"
        self.envs = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def request_seed(self, seed):
        self.pending_seed = seed

    def _build(self):
        from swarmsar.env.fast_env import FastEnv
        from swarmsar.evaluation import env_config_for, make_method

        env_cfg = yaml.safe_load((ROOT / "configs" / "pilot_received.yaml").read_text(encoding="utf-8"))["env"]
        tuned = yaml.safe_load((ROOT / "configs" / "baseline_params_received.yaml").read_text(
            encoding="utf-8"))["setups"]["main"]
        self.spec = [
            ("gnn", "Trained GNN-PPO", make_method("ppo", checkpoint=str(self.ckpt))),
            ("lawnmower", "Tuned lawnmower", make_method("lawnmower", params=tuned["lawnmower"][self.n])),
            ("star_sweep", "Star sweep", make_method("star_sweep")),
        ]
        self.envs = [FastEnv(env_config_for(m, env_cfg, {"n_drones": self.n})) for _, _, m in self.spec]
        self.params = tuned["lawnmower"][self.n]

    def _reset(self, seed):
        self.obs = [e.reset(seed=seed) for e in self.envs]
        for (_, _, m), e in zip(self.spec, self.envs, strict=True):
            m.reset(e)
        self.done = [False] * 3
        self.hist = [[] for _ in range(3)]
        self.seed = seed
        self.final = None
        self._publish()

    def _publish(self):
        panels = []
        for h_, e in zip(self.hist, self.envs, strict=True):
            if not h_ or h_[-1][0] != e.sim_time:
                h_.append((float(e.sim_time), 100.0 * e.coverage_fraction(), len(e.rescued_indices)))
        for (key, name, _), e, d in zip(self.spec, self.envs, self.done, strict=True):
            resc = set(e.rescued_indices)
            panels.append(dict(
                key=key, name=name, pos=e.pos[:, :2].copy(), alive=e.alive.copy(), done=d,
                victims=[(v[0], v[1], k in resc) for k, v in enumerate(e.victims)],
                cmap=e.coverage_map.copy(), coverage=100.0 * e.coverage_fraction(),
                collisions=int(e.collision_count.sum()), t=float(e.sim_time), rescued=len(resc),
                n_victims=len(e.victims)))
        with self.lock:
            self.snap = dict(seed=self.seed, panels=panels, final=self.final, hist=[list(h_) for h_ in self.hist])

    def _finish(self):
        from swarmsar.evaluation import time_key
        import pandas as pd
        res = []
        for (_k, name, _), e in zip(self.spec, self.envs, strict=True):
            m = e.episode_metrics()
            df = pd.DataFrame([m])
            tk_ = time_key(df)
            nv, nr = len(e.victims), len(e.rescued_indices)
            res.append((name, float(m[tk_]), nr, nv, nr == nv))
        self.final = res

    def _run(self):
        acc = 0.0
        while not self.stop:
            if self.envs is None and (not self.paused or self.pending_seed is not None):
                self.status = "loading models ..."
                try:
                    self._build()
                except Exception as ex:  # report on screen, keep the thread alive
                    self.status = f"load error: {type(ex).__name__}: {ex}"
                    self.paused, self.pending_seed = True, None
                    time.sleep(0.5)
                    continue
                self.status = "ready"
            if self.envs is not None and self.pending_seed is not None:
                s, self.pending_seed = self.pending_seed, None
                self._reset(s)
                self.status = "running" if not self.paused else "paused"
            if self.envs is None or self.paused or self.seed is None or all(self.done):
                time.sleep(0.05)
                continue
            acc += self.speed * 5 * 0.1
            n, acc = int(acc), acc - int(acc)
            for _ in range(n):
                for i, ((_, _, m), e) in enumerate(zip(self.spec, self.envs, strict=True)):
                    if self.done[i]:
                        continue
                    self.obs[i], _, dones, _ = e.step(m.act(e, self.obs[i]))
                    self.done[i] = bool(dones["__all__"])
            if all(self.done):
                self._finish()
                self.status = "episode finished"
            self._publish()
            time.sleep(0.1)


class FastEnvTab:
    def __init__(self, parent, ckpt=DEFAULT_CKPT):
        self.ckpt = Path(ckpt)
        self.engine = None
        self.frame = parent
        self.seed = random.Random().choice(SEEDS)
        parent.columnconfigure((0, 1, 2), weight=1, uniform="p")
        parent.rowconfigure(2, weight=5)
        parent.rowconfigure(3, weight=1)
        tk.Label(parent, text=TITLE.upper() + "  ·  received mode, 5 drones, same tuning seed for all three",
                 bg=BG, fg=AMBER, font=(FONT, 10, "bold"), anchor="w").grid(row=0, column=0, columnspan=3,
                                                                          sticky="ew", pady=(8, 4))
        tk.Label(parent, text="One pilot run (seed 0) that learned; 4 of 6 final runs did not (see Final results tab)",
                 bg=BG, fg=RED, font=(FONT, 10, "bold"), anchor="w").grid(row=0, column=0, columnspan=3,
                                                                       sticky="e", pady=(8, 4))
        bar = tk.Frame(parent, bg=BG)
        bar.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(0, 6))
        self.btn_play = tk.Button(bar, text="Play", width=9, command=self.toggle, bg=ACCENT, fg="#10141a",
                                  relief="flat", font=(FONT, 10, "bold"))
        self.btn_play.pack(side="left")
        tk.Button(bar, text="New seed", width=10, command=self.new_seed, bg=PANEL2, fg=TEXT, relief="flat",
                  font=F_BODY).pack(side="left", padx=6)
        tk.Button(bar, text="Restart", width=9, command=self.restart, bg=PANEL2, fg=TEXT, relief="flat",
                  font=F_BODY).pack(side="left")
        tk.Label(bar, text="Speed", bg=BG, fg=DIM, font=F_SMALL).pack(side="left", padx=(16, 4))
        self.speed = ttk.Combobox(bar, state="readonly", width=5, values=["1x", "4x", "10x", "30x"])
        self.speed.set("4x")
        self.speed.pack(side="left")
        self.speed.bind("<<ComboboxSelected>>", lambda _e: self._speed())
        self.lbl_seed = tk.Label(bar, text="", bg=BG, fg=TEXT, font=F_BODY)
        self.lbl_seed.pack(side="left", padx=18)
        self.lbl_status = tk.Label(bar, text="press Play (loads torch and checkpoint on first use)", bg=BG,
                                   fg=DIM, font=F_SMALL)
        self.lbl_status.pack(side="right")
        self.panels = []
        for i, name in enumerate(("Trained GNN-PPO", "Tuned lawnmower", "Star sweep")):
            self.panels.append(self._panel(parent, i, name))
        self.hist, self.charts = None, []
        for j, (title, idx) in enumerate((("Coverage over time (%)", 1), ("Victims rescued over time", 2))):
            cc = card(parent, title)
            cc.grid(row=3, column=0 if j == 0 else 1, columnspan=1 if j == 0 else 2, sticky="nsew",
                    padx=(0, 8) if j == 0 else 0, pady=(8, 0))
            ch = Chart(cc, lambda c, w, h, idx=idx: self._draw_hist(c, w, h, idx), height=110)
            ch.pack(fill="both", expand=True, padx=4, pady=4)
            self.charts.append(ch)
        self.final = tk.Label(parent, text="", bg=PANEL, fg=TEXT, font=F_H, anchor="w", justify="left",
                              highlightbackground=BORDER, highlightthickness=1, padx=12, pady=8)
        self.final.grid(row=4, column=0, columnspan=3, sticky="ew", pady=(8, 0))
        self.src = tk.Label(parent, text=f"Checkpoint: {self._rel(self.ckpt)}  ·  lawnmower params from "
                            "configs/baseline_params_received.yaml (main)  ·  tuning seeds 5000-5029 only",
                            bg=BG, fg=FAINT, font=F_SMALL, anchor="w")
        self.src.grid(row=5, column=0, columnspan=3, sticky="ew")
        self._refresh_labels()
        self.last = None
        parent.after(150, self._poll)

    @staticmethod
    def _rel(p):
        try:
            return str(Path(p).relative_to(ROOT))
        except ValueError:
            return str(p)

    def _panel(self, parent, col, name):
        c = card(parent, name)
        c.grid(row=2, column=col, sticky="nsew", padx=(0 if col == 0 else 8, 0))
        k = tk.Frame(c, bg=PANEL)
        k.pack(fill="x", padx=8, pady=(4, 0))
        vals = {}
        for j, (key, lab) in enumerate((("t", "Time (s)"), ("res", "Rescued"), ("cov", "Coverage"),
                                        ("col", "Collisions"))):
            k.columnconfigure(j, weight=1, uniform="q")
            f = tk.Frame(k, bg=PANEL)
            f.grid(row=0, column=j, sticky="w")
            tk.Label(f, text=lab, bg=PANEL, fg=DIM, font=(FONT, 8)).pack(anchor="w")
            vals[key] = tk.Label(f, text="n/a", bg=PANEL, fg=TEXT, font=(FONT, 14, "bold"))
            vals[key].pack(anchor="w")
        cv = tk.Canvas(c, bg="#0f1319", highlightthickness=0, height=250)
        cv.pack(fill="both", expand=True, padx=8, pady=8)
        return dict(canvas=cv, vals=vals, img=None, name=name)

    def _refresh_labels(self):
        self.lbl_seed.config(text=f"Seed {self.seed}")

    def _ensure(self):
        if self.engine is None:
            self.engine = Engine(self.ckpt)
            self._speed()

    def _speed(self):
        if self.engine:
            self.engine.speed = float(self.speed.get().rstrip("x"))

    def toggle(self):
        self._ensure()
        e = self.engine
        if e.paused:
            e.paused = False
            if e.seed is None:
                e.request_seed(self.seed)
            self._refresh_labels()
            self.btn_play.config(text="Pause")
        else:
            e.paused = True
            self.btn_play.config(text="Play")

    def new_seed(self):
        self.seed = random.choice([s for s in SEEDS if s != self.seed])
        self.restart()

    def restart(self):
        self._ensure()
        self.final.config(text="")
        self.engine.request_seed(self.seed)
        self._refresh_labels()
        self.engine.paused = False
        self.btn_play.config(text="Pause")

    def _poll(self):
        e = self.engine
        if e:
            self.lbl_status.config(text=e.status)
            with e.lock:
                snap = e.snap
            if snap is not None and snap is not self.last:
                self.last = snap
                self.hist = snap["hist"]
                self._draw(snap)
                for c in self.charts:
                    c.redraw()
        self.frame.after(150, self._poll)

    def _draw(self, snap):
        for p, d in zip(self.panels, snap["panels"], strict=True):
            v = p["vals"]
            v["t"].config(text=f"{d['t']:.1f}")
            v["res"].config(text=f"{d['rescued']} / {d['n_victims']}", fg=GREEN if d["done"] and
                            d["rescued"] == d["n_victims"] else TEXT)
            v["cov"].config(text=f"{d['coverage']:.1f} %")
            v["col"].config(text=str(d["collisions"]), fg=RED if d["collisions"] else TEXT)
            self._draw_map(p, d)
        if snap["final"]:
            parts = []
            for name, t, nr, nv, ok in snap["final"]:
                parts.append(f"{name}: {t:.1f} s" if ok else f"{name}: {t:.0f} s ({HORIZON_NOTE}, {nr}/{nv} rescued)")
            self.final.config(text=f"Seed {snap['seed']}, time to all rescued:   " + "   |   ".join(parts))

    def _draw_hist(self, c, w, h, idx):
        if not self.hist:
            return
        cols = (ACCENT, AMBER, "#8b97a6")
        names = ("GNN-PPO", "Lawnmower", "Star sweep")
        xmax = nice_max(max(60.0, max(hh[-1][0] for hh in self.hist if hh)))
        ymax = nice_max(max(max(r[idx] for r in hh) for hh in self.hist if hh) * 1.05) if idx == 1 else 5
        series = [(names[i], cols[i], [(r[0], r[idx]) for r in self.hist[i]], None) for i in range(3)]
        line_plot(c, w, h, series, xmax, ymax, "simulated time (s)", "%" if idx == 1 else "victims")

    def _draw_map(self, p, d):
        cv = p["canvas"]
        w, h = cv.winfo_width(), cv.winfo_height()
        side = max(60, min(w, h) - 4)
        ox, oy = (w - side) / 2, (h - side) / 2
        G = d["cmap"].shape[0]
        ext = G * 2.0 / 2  # metres each side (grid 150 x 2 m)
        px = side / (2 * ext)
        cv.delete("all")
        step = max(1, G // 75)  # image at <= 75 x 75 cells, zoomed to the panel
        m = d["cmap"][::step, ::step]
        rows = ["{" + " ".join("#2a4766" if m[i, j] else "#0f1319" for j in range(m.shape[1])) + "}"
                for i in range(m.shape[0] - 1, -1, -1)]  # image row = x (north up), column = y (east)
        img = tk.PhotoImage(width=m.shape[0], height=m.shape[1])
        img.put(" ".join(rows), to=(0, 0))
        zoom = max(1, int(side // m.shape[0]))
        p["img"] = img.zoom(zoom, zoom)
        cv.create_image(ox + side / 2, oy + side / 2, image=p["img"])
        cv.create_rectangle(ox, oy, ox + side, oy + side, outline=BORDER)

        def P(x, y):  # x north (up), y east (right)
            return ox + side / 2 + y * px, oy + side / 2 - x * px
        for vx, vy, ok in d["victims"]:
            x, y = P(vx, vy)
            col = GREEN if ok else RED
            cv.create_oval(x - 4, y - 4, x + 4, y + 4, outline=col, width=2, fill=col if ok else "")
        for (px_, py_), al in zip(d["pos"], d["alive"], strict=True):
            x, y = P(px_, py_)
            col = ACCENT if al else FAINT
            cv.create_polygon(x, y - 6, x + 5, y + 4, x - 5, y + 4, fill=col, outline=TEXT)
        cv.create_text(ox + 4, oy + 4, text=f"±{ext:g} m  ·  blue = covered cells", fill=FAINT,
                       font=(FONT, 8), anchor="nw")
