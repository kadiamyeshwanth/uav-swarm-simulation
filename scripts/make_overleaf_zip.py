"""Bundle paper/ for Overleaf: paper/SwarmSAR_overleaf.zip (main.tex, tables, figures, optional received_table.tex).

    python scripts/paper_tables.py; python scripts/make_paper_figures.py; python scripts/make_overleaf_zip.py
"""
from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "paper"


def main() -> None:
    z = P / "SwarmSAR_overleaf.zip"
    tex = (P / "main.tex").read_text(encoding="utf-8").replace("../results/figures/", "figures/")
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", tex)
        for name in ("table_methods.tex", "table_tests.tex", "table_runs.tex", "received_table.tex"):
            if (P / name).exists():
                zf.write(P / name, name)
        for f in sorted((P / "figures").glob("*")):
            zf.write(f, f"figures/{f.name}")
        for f in sorted((ROOT / "results" / "figures").glob("eval_fair_*.pdf")):
            zf.write(f, f"figures/{f.name}")
    print(z, z.stat().st_size, zipfile.ZipFile(z).namelist())


if __name__ == "__main__":
    main()
