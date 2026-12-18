"""Every module imports, the dashboard API answers, and (optionally) live AirSim works."""

import importlib
import os
import json
import pkgutil
import socket

import pytest

import swarmsar


def _all_modules():
    for m in pkgutil.walk_packages(swarmsar.__path__, prefix="swarmsar."):
        yield m.name


@pytest.mark.parametrize("name", sorted(_all_modules()))
def test_module_imports(name):
    importlib.import_module(name)


def test_dashboard_api_serves_telemetry(isolated_outputs):
    from swarmsar import paths
    from swarmsar.ui.dashboard import server

    client = server.app.test_client()
    assert client.get("/api/telemetry").get_json()["status"] == "waiting"

    paths.telemetry_path().write_text(json.dumps({"step": 7, "audio": {"snr_db": 4.2}}))
    server.TELEMETRY_PATH = str(paths.telemetry_path())
    assert client.get("/api/telemetry").get_json()["step"] == 7
    assert client.get("/api/audio").get_json()["snr_db"] == 4.2
    assert client.get("/").status_code == 200


def _airsim_up(port=41451) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


_LIVE_OPT_IN = os.environ.get("SWARMSAR_LIVE_TESTS") == "1"


# Opt-in: this test resets whatever simulator is listening and flies its drones, so it must
# never hijack an AirSim run someone else started. Enable with SWARMSAR_LIVE_TESTS=1.
@pytest.mark.airsim
@pytest.mark.skipif(not _LIVE_OPT_IN, reason="live AirSim test is opt-in: set SWARMSAR_LIVE_TESTS=1")
@pytest.mark.skipif(_LIVE_OPT_IN and not _airsim_up(), reason="AirSim is not running on 127.0.0.1:41451")
def test_live_airsim_reset_and_step():
    import numpy as np

    from swarmsar.env.disaster_env import DisasterEnv

    env = DisasterEnv()
    try:
        obs = env.reset()
        assert set(obs) == set(env.drone_ids)
        for _ in range(5):
            obs, _, dones, _ = env.step({d: np.zeros(3) for d in env.drone_ids})
        assert not dones["__all__"]
        for d in env.drone_ids:
            assert abs(env.positions[d][2] - env.CRUISE_ALT) < 15.0
    finally:
        env.close()
