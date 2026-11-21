import json
from pathlib import Path

import pytest

from swarmsar import paths
from swarmsar.sim import frames

REPO = Path(__file__).resolve().parent.parent


def test_spawn_offsets_read_from_repo_settings():
    settings = json.loads((REPO / "unreal/settings/settings_5drones.json").read_text())
    names = [f"Drone{i}" for i in range(1, 6)]
    offs = frames.spawn_offsets_from_settings(settings, names)
    assert offs["Drone1"] == (0.0, 0.0, 0.0)
    assert offs["Drone5"] == (0.0, 12.0, 0.0)


def test_missing_vehicle_defaults_to_origin():
    assert frames.spawn_offsets_from_settings({}, ["X"]) == {"X": (0.0, 0.0, 0.0)}
    assert frames.spawn_offsets_from_settings_string("", ["X"]) == {"X": (0.0, 0.0, 0.0)}


def test_rotated_spawn_is_rejected():
    with pytest.raises(ValueError):
        frames.spawn_offsets_from_settings({"Vehicles": {"D": {"Yaw": 90}}}, ["D"])


def test_local_world_round_trip():
    spawn = (1.0, -2.0, 0.5)
    world = frames.local_to_world((10.0, 20.0, -25.0), spawn)
    assert world == (11.0, 18.0, -24.5)
    assert frames.world_to_local(world, spawn) == (10.0, 20.0, -25.0)


def test_output_root_follows_env_var(isolated_outputs):
    assert paths.output_root() == isolated_outputs
    assert paths.telemetry_path().parent == isolated_outputs / "live"
    assert paths.rescue_packages_dir().is_dir()


def test_output_root_default_is_inside_repo(monkeypatch):
    monkeypatch.delenv("SWARMSAR_OUTPUT_DIR", raising=False)
    assert paths.output_root() == paths.REPO_ROOT / "outputs"
