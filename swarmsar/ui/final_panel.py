"""'Final results' tab: loads results/received/primary_tests.csv (written by scripts/analyse_final.py once
the final leak-free evaluation is finished). Shows a pending notice while the file does not exist; the
dashboard never reads the underlying episodes. Every number is copied from the CSV."""
from __future__ import annotations

import csv
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from swarmsar.ui.demo_dashboard import (
    ACCENT,
    AMBER,
    BG,
    COLOR,
    DIM,
    RED,
    F_BODY,
    FONT,
    TEXT,
    VIOLET,
    Chart,
    axes,
    card,
    fnum,
    nice_max,
)

RES = Path(__file__).resolve().parents[2] / "results" / "received"
PATH = RES / "primary_tests.csv"
SETUPS = ("main", "parity", "area")
NAMES = {"gnn_ppo": "GNN-PPO", "mha_ppo": "MHA-PPO"}


class FinalPanel:
    def __init__(self, parent, path: Path = PATH):
        self.path, self.parent = Path(path), parent
        self.rows = []
        self.setup = tk.StringVar(value="main")
        parent.columnconfigure(0, weight=1)
        parent.columnconfigure(1, weight=1)
        parent.rowconfigure(2, weight=5)
        parent.rowconfigure(3, weight=4)
        self.banner = tk.Label(parent, bg=BG, font=(FONT, 10, "bold"), anchor="w")
        self.banner.grid(row=0, column=0, columnspan=2, sticky="ew", pady=8)
        bar = tk.Frame(parent, bg=BG)
        bar.grid(row=1, column=0, columnspan=2, sticky="ew")
        for k in SETUPS:
            tk.Radiobutton(bar, text=k, variable=self.setup, value=k, bg=BG, fg=TEXT, selectcolor="#202833",
                           activebackground=BG, activeforeground=TEXT, font=F_BODY,
                           command=self.refresh).pack(side="left", padx=6)
        tk.Button(bar, text="Reload file", command=self.load, bg="#202833", fg=TEXT, relief="flat",
                  font=F_BODY).pack(side="right")
        cc = card(parent, "Mean horizon-penalised time to all rescued (s), PPO vs tuned lawnmower")
        cc.grid(row=2, column=0, sticky="nsew", padx=(0, 8), pady=(6, 0))
        self.chart = Chart(cc, self._draw)
        self.chart.pack(fill="both", expand=True, padx=6, pady=6)
        tc = card(parent, "Paired tests vs lawnmower (Wilcoxon, Holm over 18 tests)")
        tc.grid(row=2, column=1, sticky="nsew", pady=(6, 0))
        cols = ("n", "m", "mean", "lm", "diff", "p", "unf")
        self.tree = ttk.Treeview(tc, columns=cols, show="headings")
        for c_, w_, t in (("n", 34, "N"), ("m", 74, "Method"), ("mean", 60, "Mean"), ("lm", 70, "Lawnm."),
                          ("diff", 120, "Diff [95% CI]"), ("p", 66, "p (Holm)"), ("unf", 80, "Unfin. (P/L)")):
            self.tree.heading(c_, text=t)
            self.tree.column(c_, width=w_, anchor="w")
        self.tree.pack(fill="both", expand=True, padx=8, pady=8)
        self._extra(parent)
        self.load()

    def _extra(self, parent):
        """Learning curves figure and the README's own explanation, both read from results/received."""
        cc = card(parent, "Training success of all six final runs (results/received)")
        cc.grid(row=3, column=0, sticky="nsew", padx=(0, 8), pady=(6, 0))
        self.curve = tk.Label(cc, bg="#202833", fg=DIM, text="learning_curves_all_runs.png not found", font=F_BODY)
        self.curve.pack(fill="both", expand=True, padx=6, pady=6)
        self.curve.bind("<Configure>", lambda _e: self._curve())
        nc = card(parent, "Why (results/received/README.md, verbatim)")
        nc.grid(row=3, column=1, sticky="nsew", pady=(6, 0))
        self.notes = tk.Text(nc, bg="#1a2028", fg=TEXT, font=(FONT, 9), bd=0, highlightthickness=0, wrap="word")
        self.notes.pack(fill="both", expand=True, padx=8, pady=8)
        self.notes.insert("1.0", self._readme_part())
        self.notes.config(state="disabled")
        self._curve_ref = None

    def _readme_part(self):
        f = self.path.parent / "README.md"
        if not f.exists():
            return "README.md not found."
        out, on = [], False
        for ln in f.read_text(encoding="utf-8").splitlines():
            if ln.startswith("## "):
                on = ln.startswith(("## Why", "## What the p-values", "## Exploratory"))
                if on:
                    out.append(ln[3:].upper())
                continue
            if on and ln.strip():
                out.append(ln)
        return "\n".join(out) or "n/a"

    def _curve(self):
        img = self.path.parent / "learning_curves_all_runs.png"
        if not img.exists():
            return
        from PIL import Image, ImageTk
        w, h = max(200, self.curve.winfo_width() - 4), max(100, self.curve.winfo_height() - 4)
        im = Image.open(img)
        r = min(w / im.width, h / im.height)
        self._curve_ref = ImageTk.PhotoImage(im.resize((max(1, int(im.width * r)), max(1, int(im.height * r)))))
        self.curve.config(image=self._curve_ref, text="")

    def load(self):
        self.rows = []
        if self.path.exists():
            with self.path.open(newline="", encoding="utf-8") as f:
                self.rows = list(csv.DictReader(f))
        if self.rows:
            self.banner.config(text="FINAL LEAK-FREE EVALUATION (seeds 11000-11029, once): NEGATIVE. Learned policies slower "
                               "than tuned lawnmower in all 18 tests; 4 of 6 training runs had not learned.", fg=RED)
        else:
            self.banner.config(text="PENDING: final evaluation not finished, results/received/primary_tests.csv "
                               "does not exist yet. Nothing is shown rather than a guess.", fg=AMBER)
        self.refresh()

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        for r in self.rows:
            if r["setup"] != self.setup.get():
                continue
            p = float(r["wilcoxon_p_holm18"])
            self.tree.insert("", "end", values=(
                r["n_drones"], NAMES.get(r["method"], r["method"]), fnum(r["mean"]), fnum(r["lawnmower_mean"]),
                f"{fnum(r['diff'])} [{fnum(r['diff_lo'])}, {fnum(r['diff_hi'])}]",
                "<0.001" if p < 0.001 else f"{p:.3f}",
                f"{100 * float(r['unfinished']):.0f}% / {100 * float(r['lawnmower_unfinished']):.0f}%"))
        self.chart.redraw()

    def _draw(self, c, w, h):
        rows = [r for r in self.rows if r["setup"] == self.setup.get()]
        if not rows:
            c.create_text(w / 2, h / 2, text="no data yet", fill=DIM, font=F_BODY)
            return
        vals = {(int(r["n_drones"]), r["method"]): float(r["mean"]) for r in rows}
        vals.update({(int(r["n_drones"]), "lawnmower"): float(r["lawnmower_mean"]) for r in rows})
        ymax = nice_max(max(vals.values()) * 1.05)
        xl, xt, pw, ph = axes(c, w, h, ymax, "seconds", xb=44)
        order = ("lawnmower", "gnn_ppo", "mha_ppo")
        col = {"lawnmower": COLOR["lawnmower"], "gnn_ppo": ACCENT, "mha_ppo": VIOLET}
        gw, bw = pw / 3, pw / 3 * 0.8 / 3
        for gi, n in enumerate((3, 5, 10)):
            c.create_text(xl + gi * gw + gw / 2, xt + ph + 12, text=f"{n} drones", fill=TEXT, font=F_BODY)
            for mi, m in enumerate(order):
                if (n, m) in vals:
                    x0 = xl + gi * gw + gw * 0.1 + mi * bw
                    c.create_rectangle(x0 + 1, xt + ph - ph * vals[(n, m)] / ymax, x0 + bw - 1, xt + ph,
                                       fill=col[m], outline="")
        lx = xl
        for m in order:
            c.create_rectangle(lx, xt + ph + 28, lx + 10, xt + ph + 38, fill=col[m], outline="")
            c.create_text(lx + 14, xt + ph + 33, text=NAMES.get(m, "Lawnmower (tuned)"), fill=DIM,
                          font=(FONT, 8), anchor="w")
            lx += 130
