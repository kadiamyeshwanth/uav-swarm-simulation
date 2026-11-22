"""Power-loss-safe storage of finished evaluation jobs.

Each job's rows go to one CSV, written to a temp file, flushed to disk and renamed, so a
file that exists is complete. The file name is a hash of everything that determines the
result (settings, seeds, code, checkpoint), so stale files are never reused.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Callable, List

import pandas as pd

from swarmsar import paths

CODE = ("swarmsar/env/fast_env.py", "swarmsar/env/scenarios.py", "swarmsar/env/received.py", "swarmsar/agents/baselines.py",
        "swarmsar/agents/ppo.py", "swarmsar/evaluation.py")


def file_sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_sha() -> str:
    return hashlib.sha256("".join(file_sha(paths.REPO_ROOT / f) for f in CODE).encode()).hexdigest()


def job_path(folder: Path, spec) -> Path:
    key = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:24]
    return Path(folder) / f"{key}.csv"


def run_cached(path: Path, fn: Callable[[], List[dict]]) -> bool:
    """Run fn and store its rows unless already stored. Returns True if it ran."""
    path = Path(path)
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(fn())
    tmp = path.with_suffix(f".tmp{os.getpid()}")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        df.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return True


def load(paths_: List[Path]) -> pd.DataFrame:
    """All jobs in order; refuses to return partial results."""
    missing = [p for p in paths_ if not Path(p).exists()]
    if missing:
        raise RuntimeError(f"{len(missing)} of {len(paths_)} jobs are not finished")
    return pd.concat([pd.read_csv(p, float_precision="round_trip") for p in paths_], ignore_index=True)
