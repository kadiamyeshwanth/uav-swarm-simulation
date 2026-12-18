"""
server.py  —  UAV Swarm Operator Dashboard Backend
====================================================
Flask HTTP server that serves the operator dashboard UI and exposes
REST endpoints for live telemetry, mission data, and training metrics.

The DisasterEnv writes <output root>/live/telemetry.json every step.
This server reads it and serves it to the browser in real time.

Run:
    python -m swarmsar.ui.dashboard.server
    → Open http://localhost:5000
"""

import os
import json
import webbrowser
import threading
import time as _time

from flask import Flask, jsonify, render_template, send_from_directory

from swarmsar import paths

# ── Resolve output paths ───────────────────────────────────────────────────────
TELEMETRY_PATH  = str(paths.telemetry_path())
PACKAGES_PATH   = str(paths.rescue_packages_dir())
METRICS_CSV     = os.path.join(str(paths.training_dir()), "training_metrics.csv")

app = Flask(__name__, template_folder="templates")
app.config["JSON_SORT_KEYS"] = False


# ══════════════════════════════════════════════════════════════════════════════
# Page Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def index():
    return render_template("index.html")


# ══════════════════════════════════════════════════════════════════════════════
# API Routes
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/api/telemetry")
def api_telemetry():
    """Live drone state written by DisasterEnv every simulation step."""
    if os.path.exists(TELEMETRY_PATH):
        try:
            with open(TELEMETRY_PATH) as f:
                return jsonify(json.load(f))
        except Exception as e:
            return jsonify({"error": str(e)}), 500
    return jsonify({"status": "waiting", "message": "No simulation running yet."})


@app.route("/api/metrics")
def api_metrics():
    """Training curve data from <output root>/training/training_metrics.csv."""
    if not os.path.exists(METRICS_CSV):
        return jsonify({"Iteration": [], "Reward": [], "Coverage": [], "Rescues": []})
    try:
        import csv
        data = {"Iteration": [], "Reward": [], "Coverage": [], "Rescues": []}
        with open(METRICS_CSV, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                for k in data:
                    try:
                        data[k].append(float(row[k]))
                    except (KeyError, ValueError):
                        pass
        return jsonify(data)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/missions")
def api_missions():
    """Recent rescue packages with metadata."""
    packages = []
    if not os.path.isdir(PACKAGES_PATH):
        return jsonify(packages)
    try:
        dirs = sorted(
            [d for d in os.listdir(PACKAGES_PATH)
             if os.path.isdir(os.path.join(PACKAGES_PATH, d))],
            reverse=True
        )[:20]
        for d in dirs:
            meta = os.path.join(PACKAGES_PATH, d, "metadata.json")
            if os.path.exists(meta):
                with open(meta) as f:
                    packages.append(json.load(f))
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    return jsonify(packages)


@app.route("/api/audio")
def api_audio():
    """Last audio frame telemetry from DisasterEnv."""
    if os.path.exists(TELEMETRY_PATH):
        try:
            with open(TELEMETRY_PATH) as f:
                t = json.load(f)
                return jsonify(t.get("audio", {}))
        except Exception:
            pass
    return jsonify({})


@app.route("/api/stats")
def api_stats():
    """High-level mission statistics."""
    total_rescues   = 0
    total_packages  = 0
    yolo_confs      = []
    snr_vals        = []

    if os.path.isdir(PACKAGES_PATH):
        for d in os.listdir(PACKAGES_PATH):
            meta = os.path.join(PACKAGES_PATH, d, "metadata.json")
            if os.path.exists(meta):
                try:
                    with open(meta) as f:
                        p = json.load(f)
                    total_packages += 1
                    yc = p.get("detection", {}).get("yolo_confidence", 0)
                    sn = p.get("audio", {}).get("snr_db", 0)
                    yolo_confs.append(yc)
                    snr_vals.append(sn)
                    if p.get("status") == "CONFIRMED":
                        total_rescues += 1
                except Exception:
                    pass

    return jsonify({
        "total_rescues":  total_rescues,
        "total_packages": total_packages,
        "avg_yolo_conf":  round(sum(yolo_confs) / max(len(yolo_confs), 1), 3),
        "avg_snr_db":     round(sum(snr_vals) / max(len(snr_vals), 1), 2),
    })


@app.route("/api/evidence/<path:filename>")
def serve_evidence(filename: str):
    """Serve evidence images from rescue packages."""
    # Search all package folders for the requested image
    if os.path.isdir(PACKAGES_PATH):
        for d in os.listdir(PACKAGES_PATH):
            fpath = os.path.join(PACKAGES_PATH, d, filename)
            if os.path.exists(fpath):
                return send_from_directory(os.path.join(PACKAGES_PATH, d), filename)
    return "Not found", 404


# ══════════════════════════════════════════════════════════════════════════════
# Launcher
# ══════════════════════════════════════════════════════════════════════════════

def open_browser_delayed(url: str, delay: float = 1.5) -> None:
    """Open browser after a short delay to let Flask start."""
    def _open():
        _time.sleep(delay)
        webbrowser.open(url)
    threading.Thread(target=_open, daemon=True).start()


def main(port: int = 5000, open_browser: bool = True) -> None:
    url = f"http://localhost:{port}"
    print("=" * 55)
    print("  UAV SWARM OPERATOR DASHBOARD")
    print("=" * 55)
    print(f"  Server : {url}")
    print(f"  Data   : {paths.output_root()}")
    print("  Start the simulation to see live data.")
    print("=" * 55)
    if open_browser:
        open_browser_delayed(url)
    # Bind to localhost only: the dashboard has no authentication.
    app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False)


if __name__ == "__main__":
    main()
