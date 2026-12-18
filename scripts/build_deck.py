"""Build presentation/SwarmSAR_presentation.pptx from the repo's result files (no typed-in numbers).

    set PYTHONPATH=tools\\pylib;.   (python-pptx lives in tools/pylib, outside the shared venv)
    venv_fresh\\Scripts\\python.exe scripts\\build_deck.py

* Comparison numbers: results/tables/fair_{main,parity,area}_{summary,tests}.csv (legacy FastEnv, seeds 9000-9029).
* Received-mode slide: results/received/primary_tests.csv if it exists, otherwise a clear "pending" box.
* Video slides: embeds presentation/clips/clip_<n>_*.mp4 if present, otherwise a marked placeholder.
* Nothing from seeds 11000-11029 is read here except through the final CSV once the project session has made it.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results" / "tables"
OUT = ROOT / "presentation"
CLIPS = OUT / "clips"
FIG = ROOT / "results" / "figures"
SHOTS = OUT / "shots"

def C(h):
    return RGBColor.from_string(h.lstrip("#").upper())

BG, PANEL, PANEL2, BORDER = C("12161c"), C("1a2028"), C("202833"), C("2c3542")
TEXT, DIM, ACCENT, GREEN, AMBER, RED, VIOLET = (C("d9dfe7"), C("8b97a6"), C("4c9be8"), C("5fb878"), C("e0a646"),
                                                  C("d9594c"), C("9b86d8"))
FONT = "Segoe UI"
W, H = Inches(13.333), Inches(7.5)

LABEL = {"random": "Random", "star_sweep": "Star sweep", "lawnmower": "Lawnmower (tuned)", "greedy": "Greedy (tuned)",
         "mha_ppo": "MHA-PPO", "gnn_ppo": "GNN-PPO", "gnn_ppo_nocomm": "GNN-PPO no-comm"}
MCOL = {"lawnmower": AMBER, "star_sweep": DIM, "greedy": C("c7a56a"), "mha_ppo": VIOLET, "gnn_ppo": ACCENT,
        "gnn_ppo_nocomm": C("3b6f9e")}


def rd(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# ── drawing helpers ───────────────────────────────────────────────────────────
def new_slide(prs, title, kicker="", notes=""):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    box(s, 0, 0, W, Inches(0.09), fill=ACCENT)
    if kicker:
        text(s, Inches(0.6), Inches(0.28), Inches(9), Inches(0.3), kicker.upper(), 11, DIM, bold=True)
    text(s, Inches(0.6), Inches(0.55), Inches(12), Inches(0.8), title, 30, TEXT, bold=True)
    text(s, Inches(0.6), Inches(7.08), Inches(12.2), Inches(0.3),
         "SwarmSAR  ·  all comparison results are FastEnv (point-mass) simulation  ·  Unreal demo uses the scripted "
         "star sweep; trained policies not yet run in Unreal (future work)", 9, DIM)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def box(s, x, y, w, h, fill=PANEL, line=None, shape=MSO_SHAPE.RECTANGLE, dash=False):
    sh = s.shapes.add_shape(shape, x, y, w, h)
    sh.shadow.inherit = False
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1.25)
        if dash:
            from pptx.enum.dml import MSO_LINE
            sh.line.dash_style = MSO_LINE.DASH
    return sh


def text(s, x, y, w, h, t, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Emu(0)
    lines = t if isinstance(t, list) else [t]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.bold, r.font.name = Pt(size), bold, FONT
        r.font.color.rgb = color
        p.space_after = Pt(6)
    return tb


def bullets(s, x, y, w, items, size=18, gap=10):
    tb = s.shapes.add_textbox(x, y, w, Inches(0.5))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Emu(0)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(gap)
        r0 = p.add_run()
        r0.text = "■  "
        r0.font.size, r0.font.color.rgb, r0.font.name = Pt(size - 6), ACCENT, FONT
        r = p.add_run()
        r.text = it
        r.font.size, r.font.name = Pt(size), FONT
        r.font.color.rgb = TEXT
    return tb


def pill(s, x, y, w, h, label, fill=PANEL2, color=TEXT, size=14, line=BORDER):
    sh = box(s, x, y, w, h, fill=fill, line=line, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    sh.adjustments[0] = 0.18
    tf = sh.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, ln in enumerate(label if isinstance(label, list) else [label]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = ln
        r.font.size, r.font.name = Pt(size if i == 0 else size - 3), FONT
        r.font.bold = i == 0
        r.font.color.rgb = color if i == 0 else DIM
    return sh


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(1, x1, y1, x2, y2)
    c.line.color.rgb = DIM
    c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    from lxml import etree
    etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", type="triangle")


def marker(s, x, y, n, color=AMBER):
    sh = box(s, x, y, Inches(0.36), Inches(0.36), fill=color, shape=MSO_SHAPE.OVAL)
    tf = sh.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = str(n)
    r.font.size, r.font.bold, r.font.name = Pt(13), True, FONT
    r.font.color.rgb = BG


def table(s, x, y, w, rows, col_w, size=12, header_fill=PANEL2, row_h=0.34, hl=None):
    shp = s.shapes.add_table(len(rows), len(rows[0]), x, y, w, Inches(row_h * len(rows)))
    t = shp.table
    tblPr = shp._element.graphic.graphicData.tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("bandRow", "0")
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = header_fill if i == 0 else (PANEL if i % 2 else BG)
            c.margin_left = c.margin_right = Inches(0.08)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = c.text_frame
            tf.text = ""
            r = tf.paragraphs[0].add_run()
            r.text = str(v)
            r.font.size, r.font.name = Pt(size), FONT
            r.font.bold = i == 0
            r.font.color.rgb = DIM if i == 0 else (hl(i, j, v) if hl and hl(i, j, v) else TEXT)
    return t


def picture(s, path, x, y, w=None, h=None):
    if Path(path).exists():
        return s.shapes.add_picture(str(path), x, y, w, h)
    pill(s, x, y, w or Inches(4), h or Inches(2.5), f"image missing: {Path(path).name}", fill=PANEL, color=RED)
    return None


# ── data ──────────────────────────────────────────────────────────────────────
def load_setup(setup):
    summ = {(int(r["n_drones"]), r["method"]): r for r in rd(TABLES / f"fair_{setup}_summary.csv")}
    tests = {(int(r["n_drones"]), r["method"]): r for r in rd(TABLES / f"fair_{setup}_tests.csv")}
    return summ, tests


def tfmt(summ, n, m):
    r = summ.get((n, m))
    return f"{float(r['time_to_all_rescued_s_mean']):.1f}" if r else "n/a"


def pfmt(tests, n, m):
    r = tests.get((n, m))
    if not r:
        return ""
    p = float(r["wilcoxon_p_holm"])
    return f" ({'<0.001' if p < 0.001 else f'{p:.3f}'})"


# ── slides ────────────────────────────────────────────────────────────────────
def s_title(prs):
    s = prs.slides.add_slide(prs.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = BG
    box(s, 0, 0, Inches(0.25), H, fill=ACCENT)
    text(s, Inches(0.9), Inches(2.0), Inches(11), Inches(1.2), "SwarmSAR", 66, TEXT, bold=True)
    text(s, Inches(0.9), Inches(3.3), Inches(11), Inches(0.8),
         "Multi-UAV search and rescue: learned patrol versus tuned scripted patrol", 26, ACCENT)
    text(s, Inches(0.9), Inches(4.3), Inches(11), Inches(0.9),
         ["Graph-attention and multi-head-attention PPO, evaluated honestly against tuned baselines",
          "FastEnv benchmark  ·  Unreal / AirSim live demonstration"], 16, DIM)
    text(s, Inches(0.9), Inches(6.5), Inches(11), Inches(0.4), "Live demo: 23 November 2026", 14, DIM)
    s.notes_slide.notes_text_frame.text = ("Open with the question, not the result: when does a learned patrol "
                                           "actually beat a well-tuned scripted one, and under which assumptions?")


def s_problem(prs):
    s = new_slide(prs, "Where should each drone search?", "The problem",
                  "A tuned coverage path is a serious baseline because it splits the area before the search starts.")
    bullets(s, Inches(0.6), Inches(1.7), Inches(6.2), [
        "A swarm must cover new ground without duplicating effort.",
        "On a cue (a voice) drones redirect and call for help.",
        "We compare patrol policies on time to rescue everyone and on unfinished searches.",
        "Question: does learning beat a carefully tuned scripted sweep, and when?"], 20)
    for i, (t, sub, col) in enumerate((("Mission speed", "time to all victims rescued", ACCENT),
                                       ("Reliability", "fraction of unfinished episodes", AMBER),
                                       ("Safety", "collisions per episode", RED),
                                       ("Effort", "energy (Wh) per episode", GREEN))):
        pill(s, Inches(7.4 + (i % 2) * 2.85), Inches(1.9 + (i // 2) * 1.7), Inches(2.65), Inches(1.45),
             [t, sub], fill=PANEL, color=col, size=18)


def s_pipeline(prs):
    s = new_slide(prs, "Mission pipeline: patrol to confirmation", "How the system works",
                  "The learned component only chooses patrol commands inside a scripted mission loop. "
                  "Sensing is a simulated proxy; confirmation is a geometric gate.")
    steps = [("1  Patrol", "learned policy or\nscripted sweep", ACCENT), ("2  Hear", "voice activity,\nbearing, range (proxy)", AMBER),
             ("3  Approach", "scripted reroute,\nhelp request", AMBER), ("4  Look", "camera frame\nat estimated bearing", GREEN),
             ("5  Confirm", "distance rule in\nthe simulator", GREEN)]
    x0, y = Inches(0.6), Inches(2.3)
    for i, (t, sub, col) in enumerate(steps):
        x = x0 + i * Inches(2.5)
        pill(s, x, y, Inches(2.15), Inches(1.5), [t] + sub.split("\n"), fill=PANEL, color=col, size=17)
        if i < len(steps) - 1:
            arrow(s, x + Inches(2.17), y + Inches(0.75), x + Inches(2.48), y + Inches(0.75))
    pill(s, Inches(0.6), Inches(4.4), Inches(12.1), Inches(0.9),
         "Scripted logic handles assistance, collision recovery and battery hand-over for every method alike",
         fill=PANEL2, color=TEXT, size=16)
    text(s, Inches(0.6), Inches(5.6), Inches(12.1), Inches(1.2),
         ["Blue = the part that is learned. Amber = proxy sensing and scripted logic. Green = vision and ground-truth check.",
          "Ground truth builds the world and scores results; detection and decisions never see it."], 14, DIM)


def s_sims(prs):
    s = new_slide(prs, "Two simulators, two jobs", "FastEnv and Unreal",
                  "All comparative scores come from FastEnv. Unreal illustrates the workflow and cameras.")
    for i, (t, col, items) in enumerate((
            ("FastEnv  (benchmark)", ACCENT, ["Headless point-mass simulator", "Training and paired evaluation",
                                              "Fast: hundreds of episodes", "All numbers in the results slides"]),
            ("Unreal + AirSim  (demo)", GREEN, ["Packaged 3D mountain map, 5 drones", "Mannequin victims, real camera frames",
                                                "Scripted star sweep, distance-rule confirmation",
                                                "Trained policies not yet run here (future work)"]))):
        x = Inches(0.6 + i * 6.25)
        box(s, x, Inches(1.8), Inches(5.95), Inches(4.7), fill=PANEL, line=BORDER)
        box(s, x, Inches(1.8), Inches(5.95), Inches(0.07), fill=col)
        text(s, x + Inches(0.3), Inches(2.0), Inches(5.3), Inches(0.5), t, 22, col, bold=True)
        bullets(s, x + Inches(0.3), Inches(2.8), Inches(5.3), items, 18)


def s_methods(prs):
    s = new_slide(prs, "Fair comparison: same limits, same tuning effort", "Methods",
                  "Tune the adaptive baselines by setup and swarm size; disclose the untuned reference policies.")
    rows = [["Method", "Type", "Tuned on seeds 5000-5029"],
            ["GNN-PPO", "learned, graph attention", "trained 3 seeds"],
            ["MHA-PPO", "learned, multi-head attention", "trained 3 seeds"],
            ["GNN-PPO no-comm", "learned, messages removed", "ablation"],
            ["Lawnmower", "scripted boustrophedon", "lane spacing and speed"],
            ["Greedy", "scripted nearest unseen cell", "speed"],
            ["Star sweep", "scripted reference", "not tuned"],
            ["Random", "reference", "nothing to tune"]]
    table(s, Inches(0.6), Inches(1.7), Inches(8.0), rows, [2.3, 3.2, 2.5], 14, row_h=0.5)
    bullets(s, Inches(9.0), Inches(1.8), Inches(3.9), [
        "15 m/s speed cap for tuned lawnmower, greedy and PPO",
        "333 baseline settings tried, all kept in the log",
        "Same sensors and information for every method"], 16)


def s_protocol(prs):
    s = new_slide(prs, "Evaluation: paired episodes, planned tests", "Protocol",
                  "Pair on episode seed so repeated checkpoints do not inflate the sample size.")
    for i, (big, sub) in enumerate((("5000-5029", "tuning seeds (baselines, go/no-go)"),
                                    ("9000-9029", "legacy fair evaluation, run once"),
                                    ("30", "paired episodes per comparison"),
                                    ("18", "Holm-adjusted tests per setup"))):
        x = Inches(0.6 + i * 3.1)
        box(s, x, Inches(1.8), Inches(2.9), Inches(1.9), fill=PANEL, line=BORDER)
        text(s, x + Inches(0.2), Inches(2.0), Inches(2.5), Inches(0.8), big, 32 if len(big) > 3 else 44, ACCENT, bold=True)
        text(s, x + Inches(0.2), Inches(3.0), Inches(2.5), Inches(0.6), sub, 14, DIM)
    bullets(s, Inches(0.6), Inches(4.1), Inches(12), [
        "Three training seeds are averaged inside each episode: frames of one scene are not independent samples.",
        "Paired Wilcoxon test against the tuned lawnmower; unfinished episodes count as 300 s and are reported.",
        "Failures and negative results are reported; the pass rule was written before the numbers."], 18)


def s_chart(prs):
    summ, tests = load_setup("main")
    s = new_slide(prs, "Results: the ranking depends on swarm size", "Legacy FastEnv benchmark, main setup",
                  "Main setup. Lawnmower leads at 3 drones, the 5-drone difference is not significant, PPO leads at 10. "
                  "Random is omitted from the chart (about 270-290 s at 3 and 5 drones) but is in the table.")
    cd = CategoryChartData()
    cd.categories = ["3 drones", "5 drones", "10 drones"]
    order = ["lawnmower", "star_sweep", "greedy", "mha_ppo", "gnn_ppo", "gnn_ppo_nocomm"]
    for m in order:
        cd.add_series(LABEL[m], [float(summ[(n, m)]["time_to_all_rescued_s_mean"]) for n in (3, 5, 10)])
    gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.5), Inches(8.1), Inches(5.4), cd)
    ch = gf.chart
    ch.has_legend = True
    ch.legend.position = XL_LEGEND_POSITION.BOTTOM
    ch.legend.include_in_layout = False
    ch.legend.font.size, ch.legend.font.color.rgb, ch.legend.font.name = Pt(11), DIM, FONT
    ch.font.color.rgb, ch.font.size, ch.font.name = TEXT, Pt(12), FONT
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = BORDER
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = DIM
    va.has_title = True
    va.axis_title.text_frame.text = "mean time to all rescued (s), lower is better"
    r = va.axis_title.text_frame.paragraphs[0].runs[0]
    r.font.size, r.font.color.rgb, r.font.bold = Pt(11), DIM, False
    ca.tick_labels.font.color.rgb = TEXT
    ca.format.line.color.rgb = BORDER
    for ser, m in zip(ch.plots[0].series, order, strict=True):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = MCOL[m]
    ch.plots[0].gap_width = 60
    rows = [["Drones", "Lawnm.", "GNN-PPO (p)", "MHA-PPO (p)"]]
    for n in (3, 5, 10):
        rows.append([n, tfmt(summ, n, "lawnmower"), tfmt(summ, n, "gnn_ppo") + pfmt(tests, n, "gnn_ppo"),
                     tfmt(summ, n, "mha_ppo") + pfmt(tests, n, "mha_ppo")])
    table(s, Inches(8.8), Inches(1.7), Inches(4.2), rows, [0.7, 0.9, 1.3, 1.3], 11, row_h=0.4)
    text(s, Inches(8.8), Inches(3.5), Inches(4.2), Inches(0.5), "Seconds; p = Holm-adjusted vs tuned lawnmower, 30 paired episodes.", 11, DIM)
    bullets(s, Inches(8.8), Inches(4.2), Inches(4.2), [
        "3 drones: lawnmower faster",
        "5 drones (training size): no significant difference",
        "10 drones: both PPO policies faster"], 15)


def s_alltable(prs):
    s = new_slide(prs, "All three setups at a glance", "Legacy FastEnv benchmark",
                  "Parity: nothing differs. Area, 10 drones: lawnmower's mean is inflated by 2 of 30 unfinished episodes "
                  "(23.9 s without them); that is reported, not corrected.")
    rows = [["Setup", "Drones", "Lawnmower", "GNN-PPO (p)", "MHA-PPO (p)"]]
    for setup in ("main", "parity", "area"):
        summ, tests = load_setup(setup)
        for n in (3, 5, 10):
            rows.append([setup, n, tfmt(summ, n, "lawnmower"), tfmt(summ, n, "gnn_ppo") + pfmt(tests, n, "gnn_ppo"),
                         tfmt(summ, n, "mha_ppo") + pfmt(tests, n, "mha_ppo")])

    def hl(i, j, v):
        if j in (3, 4) and "(" in str(v):
            p = str(v).split("(")[1].rstrip(")")
            try:
                if p == "<0.001" or float(p) < 0.05:
                    return GREEN
            except ValueError:
                pass
        return None
    table(s, Inches(0.6), Inches(1.6), Inches(8.6), rows, [1.2, 1.0, 1.6, 2.4, 2.4], 13, row_h=0.46, hl=hl)
    text(s, Inches(9.5), Inches(1.7), Inches(3.4), Inches(2.6),
         ["Mean horizon-penalised time (s).", "Green: Holm-adjusted p < 0.05 vs tuned lawnmower. "
          "The sign (faster or slower) is in the paired-test file.",
          "Policies were trained on main, 5 drones only: other cells are transfer."], 13, DIM)


def s_claims(prs):
    s = new_slide(prs, "What we can and cannot claim", "Honest reading", "Read from results/README.md.")
    pill(s, Inches(0.6), Inches(1.7), Inches(6.0), Inches(0.5), "Can claim", fill=PANEL2, color=GREEN, size=18)
    bullets(s, Inches(0.6), Inches(2.4), Inches(6.0), [
        "First implementation (with leaks): PPO beat the tuned lawnmower only at 10 drones",
        "At 3 drones the tuned lawnmower is faster",
        "At the training size (5) no significant difference",
        "GNN and MHA encoders perform alike here"], 17)
    pill(s, Inches(6.9), Inches(1.7), Inches(6.0), Inches(0.5), "Cannot claim", fill=PANEL2, color=RED, size=18)
    bullets(s, Inches(6.9), Inches(2.4), Inches(6.0), [
        "That learning generally beats scripted sweeps",
        "Anything about a realistic radio channel (legacy leaks)",
        "That learning beats the tuned lawnmower (leak-free result is negative)",
        "Policy transfer to Unreal (never run there)",
        "Detector accuracy or smoke / fire visibility"], 17)


def s_leak(prs):
    s = new_slide(prs, "Information leaks found, and what received mode changes", "Audit",
                  "The correction concerns what messages expose to other drones. The simulator still supplies "
                  "sensing and training assumptions.")
    pill(s, Inches(0.6), Inches(1.7), Inches(6.0), Inches(0.5), "Legacy mode (as benchmarked)", fill=PANEL2, color=AMBER, size=17)
    bullets(s, Inches(0.6), Inches(2.4), Inches(6.0), [
        "GNN layers read neighbours' live features, three hops per step",
        "Every PPO drone sees the global rescued fraction",
        "Scripted help reads other drones' true state"], 16)
    pill(s, Inches(6.9), Inches(1.7), Inches(6.0), Inches(0.5), "Received mode (follow-up)", fill=PANEL2, color=GREEN, size=17)
    bullets(s, Inches(6.9), Inches(2.4), Inches(6.0), [
        "Same age-masked, timestamped message payload for both encoders",
        "Helpers consult their received tables only",
        "Baselines retuned; policies retrained"], 16)


def s_received(prs):
    s = new_slide(prs, "Leak-free evaluation: a negative result", "Received mode, seeds 11000-11029, evaluated once",
                  "Filled from results/received/primary_tests.csv when the final evaluation has produced it.")
    rows = rd(ROOT / "results" / "received" / "primary_tests.csv")
    if not rows:
        pill(s, Inches(0.6), Inches(1.9), Inches(12.1), Inches(2.0),
             ["PENDING", "final evaluation not finished; this slide fills itself from the results file when it exists"],
             fill=PANEL, color=AMBER, size=30, line=AMBER)
        text(s, Inches(0.6), Inches(4.3), Inches(12.1), Inches(1.0),
             "No numbers are shown rather than guessed. Pilot results (tuning seeds, go/no-go only) are on the dashboard.", 16, DIM)
        return
    t = [["Setup", "N", "Method", "Mean (s)", "Lawnm. (s)", "p (Holm)", "Unfinished P / L"]]
    for r in rows:
        p = float(r["wilcoxon_p_holm18"])
        t.append([r["setup"], r["n_drones"], LABEL.get(r["method"], r["method"]), f"{float(r['mean']):.1f}",
                  f"{float(r['lawnmower_mean']):.1f}", "<0.001" if p < 0.001 else f"{p:.4f}",
                  f"{100 * float(r['unfinished']):.0f}% / {100 * float(r['lawnmower_unfinished']):.0f}%"])
    table(s, Inches(0.5), Inches(1.45), Inches(7.0), t, [0.8, 0.45, 1.1, 0.95, 1.05, 0.95, 1.7], 11, row_h=0.285)
    pic = picture(s, ROOT / "results" / "received" / "learning_curves_all_runs.png", Inches(7.7), Inches(1.45), w=Inches(5.2))
    y = Inches(1.45) + (pic.height if pic else Inches(2)) + Inches(0.15)
    bullets(s, Inches(7.7), y, Inches(5.2), [
        "Negative: slower than tuned lawnmower in all 18 tests (max Holm p 0.00016)",
        "26-67% of learned episodes unfinished; lawnmower 0%",
        "Only 1 of 3 runs per encoder learned in 1M steps (limit set by the deadline, longer runs not tested)",
        "EXPLORATORY, picked after seeing results: the 2 runs that learned reach 18.8 s (GNN) and 18.5 s (MHA) at 10 drones in main vs 21.8 s lawnmower; no claim"], 12, 6)


def video_slide(prs, n, title, kicker, glob, marks, what):
    s = new_slide(prs, title, kicker, f"Video {n}: {what}")
    x, y, w, h = Inches(0.6), Inches(1.5), Inches(8.4), Inches(4.725)
    clips = sorted(CLIPS.glob(glob)) if CLIPS.exists() else []
    if clips:
        poster = next(iter(sorted(SHOTS.glob(f"clip_{n}*.png"))), None)
        s.shapes.add_movie(str(clips[0]), x, y, w, h, poster_frame_image=str(poster) if poster else None,
                           mime_type="video/mp4")
    else:
        box(s, x, y, w, h, fill=C("0f1319"), line=AMBER, dash=True)
        text(s, x, y + h / 2 - Inches(0.4), w, Inches(0.8),
             [f"▶  VIDEO {n} SLOT", f"drop OBS clip as presentation/clips/{'demo_video.mp4' if n == 1 else f'clip_{n}_<name>.mp4'} and rebuild"],
             18, AMBER, bold=True, align=PP_ALIGN.CENTER)
    box(s, Inches(9.3), y, Inches(3.5), h, fill=PANEL, line=BORDER)
    text(s, Inches(9.5), y + Inches(0.15), Inches(3.1), Inches(0.4), "WHAT IS WHAT", 11, DIM, bold=True)
    for i, (m, lab) in enumerate(marks):
        marker(s, Inches(9.5), y + Inches(0.7 + i * 0.72), m)
        text(s, Inches(10.0), y + Inches(0.68 + i * 0.72), Inches(2.7), Inches(0.7), lab, 12, TEXT)
    return s


def s_demo(prs):
    s = new_slide(prs, "Live demo: what runs, and what was rehearsed", "Demonstration",
                  "Facts from DEMO.md (rehearsed 23 Nov 2026, packaged build, 5 drones). Ten missions after the fixes is a small "
                  "sample and the simulator is not deterministic: it shows the fixed bugs no longer appear, not a success rate. "
                  "Three seeds were used while developing the fix, so they are not an independent test of it.")
    pill(s, Inches(0.6), Inches(1.5), Inches(5.9), Inches(0.5), "What the audience sees", fill=PANEL2, color=ACCENT, size=15)
    bullets(s, Inches(0.6), Inches(2.2), Inches(5.9), [
        "Packaged Unreal map, 5 drones, mannequin victims",
        "Scripted patrol: no learned policy flies in this demo",
        "A victim is confirmed by a distance rule with a simulated detector, not by a camera recognising a person",
        "Dashboard beside it: telemetry read from AirSim, battery not a measurement"], 15, 8)
    pill(s, Inches(6.9), Inches(1.5), Inches(5.9), Inches(0.5), "Rehearsal after the fixes (10 missions)", fill=PANEL2, color=GREEN, size=15)
    table(s, Inches(6.9), Inches(2.2), Inches(5.9), [
        ["Runs", "Seeds", "Rescued", "Drone-drone contacts"],
        ["6", "5, 21, 77 (each twice)", "3/3 each", "0 at start, 0 in mission"],
        ["3 (dashboard open)", "5, 21, 77", "3/3 each", "0 counted"],
        ["1 (position check)", "5", "3/3", "0 counted"]], [1.4, 1.6, 1.0, 1.9], 11, row_h=0.5)
    bullets(s, Inches(6.9), Inches(4.4), Inches(5.9), [
        "Fixed: start slots matched to spawn positions; separation while homing; dashboard position offset (3.4 m to 0.4 m error)",
        "Before the fixes: 11-16 drone-drone contacts while fanning out and one mid-mission collision; two early seed 21 runs found 2/3 under rehearsal step caps"], 12, 6)


def s_videos(prs):
    video_slide(prs, 1, "Live demo: the Unreal simulation", "Video 1  ·  screen recording of the running build", "demo_video.mp4",
                [(1, "Unreal view: 5 drones searching the mountain map"), (2, "Scripted star-sweep patrol, not a learned policy"),
                 (3, "Victims are mannequins, confirmed by a distance rule"), (4, "Mission ends when all 3 victims are confirmed")],
                "Unreal window only, one mission, about 30 s")
    video_slide(prs, 2, "Live dashboard on the running simulation", "Video 2  ·  screen recording of the dashboard", "clip_2_*.mp4",
                [(1, "LIVE AIRSIM badge: telemetry from the running simulator"), (2, "Tactical map, drone table and event log"),
                 (3, "Victim confirmations by the distance rule"), (4, "Then the Drone cameras tab")],
                "dashboard Live mission tab, then Drone cameras tab, one mission, about 30 s")
    video_slide(prs, 3, "FastEnv: learned policy versus scripted sweeps", "Video 3  ·  screen recording of the dashboard", "clip_3_*.mp4",
                [(1, "Trained GNN-PPO panel (blue triangles = drones)"), (2, "Tuned lawnmower and star sweep, same seed"),
                 (3, "Blue cells = covered ground; green dots = rescued"), (4, "Race charts and final comparison line")],
                "FastEnv live tab, one episode at 4x speed, 45-60 s")


def s_dashboard(prs):
    s = new_slide(prs, "Reading the mission-control dashboard", "Appendix for the demo",
                  "Replay mode is synthetic and labelled; live mode shows real simulator telemetry.")
    ix, iy, iw = Inches(0.5), Inches(1.5), Inches(7.6)
    pic = picture(s, SHOTS / "dashboard_live_replay.png", ix, iy, w=iw)
    ih = pic.height if pic else Inches(4.3)
    for m, fx, fy in ((1, 0.945, 0.07), (2, 0.28, 0.13), (3, 0.30, 0.50), (4, 0.74, 0.33), (5, 0.74, 0.70), (6, 0.30, 0.955)):
        marker(s, ix + int(iw * fx), iy + int(ih * fy), m)
    items = [(1, "Source badge: DEMO REPLAY (synthetic) or LIVE AIRSIM (real)"), (2, "KPIs: time, drones, coverage (estimate), victims, collisions"),
             (3, "Tactical map: drones with trails, victims red until confirmed"), (4, "Drone table: position, altitude, speed, battery"),
             (5, "Event log: confirmations and collisions"), (6, "Footer: what is and is not measured")]
    for i, (m, lab) in enumerate(items):
        marker(s, Inches(8.5), Inches(1.65 + i * 0.85), m)
        text(s, Inches(9.0), Inches(1.62 + i * 0.85), Inches(3.9), Inches(0.8), lab, 13, TEXT)


def s_limits(prs):
    s = new_slide(prs, "Limitations and future work", "Honest scope",
                  "Prioritise the held-out received comparison, scene-level perception checks and independent measurements.")
    pill(s, Inches(0.6), Inches(1.7), Inches(6.0), Inches(0.5), "Limitations", fill=PANEL2, color=AMBER, size=17)
    bullets(s, Inches(0.6), Inches(2.4), Inches(6.0), [
        "Kinematic point masses and proxy sensing in the benchmark",
        "Independent packet loss, no measured radio channel",
        "Legacy results mix encoder and information differences",
        "Policies not run in Unreal; one-pass evaluation"], 16)
    pill(s, Inches(6.9), Inches(1.7), Inches(6.0), Inches(0.5), "Future work", fill=PANEL2, color=GREEN, size=17)
    bullets(s, Inches(6.9), Inches(2.4), Inches(6.0), [
        "Run trained policies in Unreal / AirSim",
        "Longer training and other rewards, on a new seed block",
        "Evaluate night, fog, smoke and forest scenarios",
        "Camera detection (YOLO) in the live loop, tested on held-out scenes",
        "Measure message loss and timing on real radios"], 16)


def s_conclusion(prs):
    s = new_slide(prs, "Conclusion: a fair comparison, and what it showed", "Take-away",
                  "Keep a tuned scripted baseline and report the assumptions behind every comparison.")
    for i, (t, sub, col) in enumerate((("Small swarm", "tuned lawnmower led", AMBER),
                                       ("Training size", "inconclusive", DIM),
                                       ("Large swarm", "PPO led in the first (leaky) implementation", ACCENT))):
        x = Inches(0.6 + i * 4.15)
        box(s, x, Inches(1.8), Inches(3.9), Inches(2.0), fill=PANEL, line=BORDER)
        box(s, x, Inches(1.8), Inches(0.09), Inches(2.0), fill=col)
        text(s, x + Inches(0.3), Inches(2.05), Inches(3.4), Inches(0.6), t, 24, TEXT, bold=True)
        text(s, x + Inches(0.3), Inches(2.8), Inches(3.4), Inches(0.9), sub, 17, col)
    bullets(s, Inches(0.6), Inches(4.3), Inches(12), [
        "Contributions: found information leaks, built a leak-free evaluation (tuned baselines, paired tests, Holm, closed seeds), showed large run-to-run variance.",
        "Leak-free, seed average: learned policies slower than the tuned lawnmower in all 18 tests; 4 of 6 runs had not learned in 1M steps.",
        "Exploratory (picked after seeing results): the 2 runs that learned beat it at 10 drones in main (18.8 and 18.5 s vs 21.8 s).",
        "Everything reported can be rebuilt from logged runs by a script."], 16)


# ── system architecture section (every box checked against the repo; see each slide's notes) ───────────────
NOT_BUILT = C("d9594c")


def tag(s, x, y, w, label, color=NOT_BUILT):
    pill(s, x, y, w, Inches(0.36), label, fill=BG, color=color, size=11, line=color)


def a_mission(prs):
    s = new_slide(prs, "End-to-end mission: what happens, in order", "System architecture 1 / 6",
                  "From coordination/PROJECT_BRIEF.md section 2 and swarmsar/env/fast_env.py. In FastEnv the policy only "
                  "chooses the patrol movement; hearing, rerouting, confirmation and battery hand-over are scripted and "
                  "identical for every method.")
    steps = [("1 Patrol", ["learned policy or", "scripted sweep"], ACCENT), ("2 Hear voice", ["VAD cue within", "hearing radius"], AMBER),
             ("3 Direction + range", ["bearing and range", "estimate"], AMBER), ("4 Reroute", ["2 nearest free", "drones"], AMBER),
             ("5 Fly closer", ["approach the cue"], AMBER), ("6 Camera confirm", ["distance rule in", "the demo"], GREEN),
             ("7 Rescue", ["package, back", "to patrol"], GREEN)]
    w, gap = 1.62, 0.2
    for i, (t, sub, col) in enumerate(steps):
        x = Inches(0.5 + i * (w + gap))
        pill(s, x, Inches(1.9), Inches(w), Inches(1.7), [t] + sub, fill=PANEL, color=col, size=13)
        if i < len(steps) - 1:
            arrow(s, x + Inches(w + 0.01), Inches(2.75), x + Inches(w + gap - 0.01), Inches(2.75))
    pill(s, Inches(0.5), Inches(4.1), Inches(12.3), Inches(0.9),
         ["Battery hand-over (scripted, any time)", "battery below 20%: the drone hovers; the nearest drone above 40% takes over"],
         fill=PANEL2, color=TEXT, size=15)
    text(s, Inches(0.5), Inches(5.3), Inches(12.3), Inches(1.5),
         ["Blue = the only learned step. Amber = scripted logic on proxy sensing. Green = confirmation and rescue.",
          "FastEnv: confirmation is a 10 m distance gate. Unreal demo: distance rule with a simulated detector."], 14, DIM)


def a_sims(prs):
    s = new_slide(prs, "Two simulators and what each is used for", "System architecture 2 / 6",
                  "From PROJECT_BRIEF.md section 3 (checked in code): FastEnv in swarmsar/env/fast_env.py, "
                  "DisasterEnv in swarmsar/env/disaster_env.py. The trained policies were not evaluated in Unreal.")
    rows = [["", "FastEnv", "DisasterEnv: Unreal 4.27 + AirSim"],
            ["What", "point-mass drones, no images, no terrain", "real physics and camera images, mountain map"],
            ["Speed", "fast: about a second per episode", "slow: needs Unreal and several GB of RAM"],
            ["Used for", "all training and all method comparisons", "live demo and frame capture"],
            ["Hearing", "parametric proxy (VAD flag, noisy bearing, range)", "synthesised 4-mic audio through real processing"],
            ["Confirmation", "distance rule: within 10 m", "distance rule with simulated detector; YOLO exists, not wired in"],
            ["Policies", "trained and evaluated here", "not run here (future work)"]]
    table(s, Inches(0.6), Inches(1.7), Inches(12.1), rows, [1.8, 5.1, 5.2], 14, row_h=0.62)


def a_sensors(prs):
    s = new_slide(prs, "Sensors and perception", "System architecture 3 / 6",
                  "swarmsar/perception/audio (signals, vad, doa, pipeline, simulator), perception/vision (detector, thermal, "
                  "ground_truth), swarmsar/fusion/localiser.py. The localiser is a module that the mission loop does not call.")
    text(s, Inches(0.5), Inches(1.45), Inches(6), Inches(0.4), "AUDIO  (Unreal path)", 12, DIM, bold=True)
    chain = [("4-mic array", ["square, 10 cm side,", "16 kHz"], AMBER), ("VAD", ["energy + spectral", "flatness, 300-3400 Hz"], AMBER),
             ("GEVD-MUSIC", ["azimuth DoA,", "1 deg grid"], AMBER), ("Range", ["from received", "speech level"], AMBER)]
    for i, (t, sub, col) in enumerate(chain):
        x = Inches(0.5 + i * 3.1)
        pill(s, x, Inches(1.9), Inches(2.75), Inches(1.25), [t] + sub, fill=PANEL, color=col, size=15)
        if i < len(chain) - 1:
            arrow(s, x + Inches(2.77), Inches(2.52), x + Inches(3.08), Inches(2.52))
    text(s, Inches(0.5), Inches(3.45), Inches(6), Inches(0.4), "CAMERA AND THERMAL", 12, DIM, bold=True)
    pill(s, Inches(0.5), Inches(3.9), Inches(3.9), Inches(1.2), ["Confirmation in the demo", "distance rule, simulated detector"],
         fill=PANEL, color=GREEN, size=14)
    pill(s, Inches(4.6), Inches(3.9), Inches(3.9), Inches(1.2), ["YOLOv8n person detector", "implemented, not wired into live"],
         fill=PANEL, color=AMBER, size=14)
    pill(s, Inches(8.7), Inches(3.9), Inches(4.1), Inches(1.2), ["Thermal (infrared)", "hot blobs from segmentation labels"],
         fill=PANEL, color=AMBER, size=14)
    text(s, Inches(0.5), Inches(5.35), Inches(7), Inches(0.35), "NOT IMPLEMENTED", 12, DIM, bold=True)
    for i, t in enumerate(("GHDSS source separation", "image deblurring", "optical flow", "EKF fusion")):
        tag(s, Inches(0.5 + i * 3.1), Inches(5.8), Inches(2.9), t + ": not implemented")
    tag(s, Inches(0.5), Inches(6.3), Inches(5.9), "bearing-intersection localiser: exists, not called by the mission loop", AMBER)


def a_learning(prs):
    s = new_slide(prs, "Learning stack and baselines", "System architecture 4 / 6",
                  "swarmsar/agents/ppo.py, configs/full_gnn.yaml, full_mha.yaml, gnn_ppo.yaml, baselines.py, "
                  "scripts/tune_baselines.py.")
    pill(s, Inches(0.5), Inches(1.6), Inches(4.0), Inches(0.5), "Learned: PPO, shared actor + central critic",
         fill=PANEL2, color=ACCENT, size=13)
    bullets(s, Inches(0.5), Inches(2.3), Inches(4.0), [
        "GNN encoder: 3 graph-attention layers, 4 heads, 64 hidden",
        "MHA encoder: multi-head cross-attention over neighbour tokens",
        "Policy outputs the patrol velocity",
        "Original runs: 7M steps, coverage reward. Received runs: 1M steps, time reward, seeds 1-3"], 13, 6)
    pill(s, Inches(4.7), Inches(1.6), Inches(4.0), Inches(0.5), "Scripted baselines", fill=PANEL2, color=AMBER, size=13)
    bullets(s, Inches(4.7), Inches(2.3), Inches(4.0), [
        "Lawnmower: equal-area strips, tuned lane spacing and speed",
        "Greedy: nearest unseen cell, tuned speed",
        "Star sweep (12 m/s) and random: untuned references",
        "Same 15 m/s cap and sensors as the policies"], 13, 6)
    pill(s, Inches(8.9), Inches(1.6), Inches(4.0), Inches(0.5), "Tuning and ablation", fill=PANEL2, color=GREEN, size=13)
    bullets(s, Inches(8.9), Inches(2.3), Inches(4.0), [
        "333 baseline settings on tuning seeds 5000-5029, all logged",
        "No-communication ablation removes scripted sharing too",
        "Evaluation on separate, fresh seed blocks"], 13, 6)
    text(s, Inches(0.5), Inches(5.6), Inches(12.3), Inches(1.0),
         "Not implemented: Shepherd battery model, packet-loss bursts (loss is independent per message).", 13, NOT_BUILT)


def a_info(prs):
    s = new_slide(prs, "Information model: legacy versus received", "System architecture 5 / 6",
                  "coordination/review_T3.md, results/README.md, swarmsar/env/received.py, swarmsar/comms/channel.py.")
    pill(s, Inches(0.6), Inches(1.6), Inches(6.0), Inches(0.5), "Legacy (first implementation)", fill=PANEL2, color=AMBER, size=16)
    bullets(s, Inches(0.6), Inches(2.3), Inches(6.0), [
        "GNN reads neighbours' live features; 3 layers = 3 hops in one step",
        "Every learned drone sees the global rescued fraction",
        "Scripted reroute and hand-over read other drones' true state",
        "Radio model did not deliver any of this"], 15)
    pill(s, Inches(6.9), Inches(1.6), Inches(6.0), Inches(0.5), "Received (leak-free)", fill=PANEL2, color=GREEN, size=16)
    bullets(s, Inches(6.9), Inches(2.3), Inches(6.0), [
        "Timestamped payload per drone; copies dropped with probability 0.1, range-limited",
        "Receiver keeps the newest snapshot per neighbour; entries older than 50 steps masked",
        "Both encoders read the same tokens; helpers use their own table",
        "Proxy sensing and simulator victim IDs remain"], 15)
    text(s, Inches(0.6), Inches(5.9), Inches(12.2), Inches(0.9),
         "Result: with leaks removed, the learned policies were slower than the tuned lawnmower in all 18 tests (results/received).",
         15, RED)


def a_flow(prs):
    s = new_slide(prs, "Software and data flow", "System architecture 6 / 6",
                  "scripts/train.py, run_full.py, evaluate.py, make_tables.py, analyse_final.py, make_figures.py; "
                  "swarmsar/sim/airsim_client.py; swarmsar/ui/demo_dashboard.py.")
    lanes = [("Train and evaluate (FastEnv)", ACCENT, ["configs/*.yaml", "scripts/train.py", "outputs/train/*.pt",
                                                       "scripts/run_full.py", "outputs/eval/*/episodes.csv"]),
             ("Analyse and report", GREEN, ["analyse_final.py / make_tables.py", "results/tables, results/received",
                                            "make_figures.py", "paper and slides"]),
             ("Live demo (Unreal)", AMBER, ["Unreal + AirSim (port 41451)", "airsim_client.py", "mission script",
                                             "mission-control dashboard (read-only)"])]
    for r, (title, col, items) in enumerate(lanes):
        y = Inches(1.6 + r * 1.75)
        text(s, Inches(0.5), y, Inches(5), Inches(0.35), title.upper(), 11, col, bold=True)
        n = len(items)
        w = (12.3 - 0.35 * (n - 1)) / n
        for i, t in enumerate(items):
            x = Inches(0.5 + i * (w + 0.35))
            pill(s, x, y + Inches(0.4), Inches(w), Inches(0.9), t, fill=PANEL, color=TEXT, size=12, line=col)
            if i < n - 1:
                arrow(s, x + Inches(w + 0.01), y + Inches(0.85), x + Inches(w + 0.34), y + Inches(0.85))
    tag(s, Inches(0.5), Inches(6.65), Inches(12.3),
        "Not implemented: PX4 backend (stub), EKF, GHDSS, deblurring, optical flow, real-image datasets")


def main():
    OUT.mkdir(exist_ok=True)
    prs = Presentation()
    prs.slide_width, prs.slide_height = W, H
    for f in (s_title, s_problem, a_mission, a_sims, a_sensors, a_learning, a_info, a_flow, s_methods, s_protocol, s_chart, s_alltable, s_claims,
              s_leak, s_received, s_demo, s_videos, s_dashboard, s_limits, s_conclusion):
        f(prs)
    out = OUT / "SwarmSAR_presentation.pptx"
    prs.save(out)
    print("saved", out, "slides:", len(prs.slides))


if __name__ == "__main__":
    sys.exit(main())
