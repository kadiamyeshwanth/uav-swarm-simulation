import pytest

from tests.fake_airsim import FakeAirSimClient

# Same spawn layout as unreal/settings/settings_5drones.json
LIVE_SPAWNS = {
    "Drone1": (0.0, 0.0, 0.0),
    "Drone2": (0.0, 3.0, 0.0),
    "Drone3": (0.0, 6.0, 0.0),
    "Drone4": (0.0, 9.0, 0.0),
    "Drone5": (0.0, 12.0, 0.0),
}


@pytest.fixture(autouse=True)
def isolated_outputs(tmp_path, monkeypatch):
    """Every test writes run outputs into its own temp folder."""
    monkeypatch.setenv("SWARMSAR_OUTPUT_DIR", str(tmp_path / "outputs"))
    return tmp_path / "outputs"


@pytest.fixture
def fake_client():
    return FakeAirSimClient(dict(LIVE_SPAWNS))


@pytest.fixture
def make_env(monkeypatch, fake_client):
    """Build a DisasterEnv wired to the fake client, with sleeps removed."""
    import swarmsar.env.disaster_env as de

    monkeypatch.setattr(de, "connect", lambda ip="127.0.0.1": fake_client)
    monkeypatch.setattr(de.time, "sleep", lambda _s: None)

    def _make(seed=0):
        env = de.DisasterEnv(seed=seed)
        return env

    return _make
