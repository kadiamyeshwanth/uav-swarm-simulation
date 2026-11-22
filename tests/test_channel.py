"""Isolated transport tests. Statistical checks use an always-in-range link."""

from dataclasses import replace

import numpy as np

from swarmsar.comms import DroneState, GilbertElliottChannel, NeighborTable, ReceivedMessage


def _state(x: float = 0.0, **changes) -> DroneState:
    return replace(
        DroneState(
            position=(x, 0.0, 0.0),
            velocity=(1.0, 0.0, 0.0),
            battery=75.0,
            mission_state=0,
            delegated=False,
            alive=True,
            known_rescued_ids=frozenset(),
        ),
        **changes,
    )


def _channel(n: int = 2, **changes) -> GilbertElliottChannel:
    config = {
        "seed": 17,
        "p_good_to_bad": 0.0,
        "p_bad_to_good": 0.0,
        "range_m": 10.0,
    }
    return GilbertElliottChannel(n, **(config | changes))


def _loss_trace(steps: int, seed: int) -> np.ndarray:
    channel = _channel(seed=seed, p_good_to_bad=0.08, p_bad_to_good=0.25)
    states = (_state(), _state(1))
    losses = np.empty((steps, 2), dtype=bool)
    for step in range(steps):
        channel.exchange(step, states)
        for receiver, table in enumerate(channel.tables):
            message = table.latest(1 - receiver)
            losses[step, receiver] = message is None or message.send_step != step
    return losses


def test_seeded_loss_is_reproducible_and_direction_specific():
    losses = _loss_trace(512, seed=71)
    np.testing.assert_array_equal(losses, _loss_trace(512, seed=71))
    assert np.any(losses != _loss_trace(512, seed=72))
    assert np.any(losses[:, 0] != losses[:, 1])


def test_loss_rate_and_complete_burst_length_match_theory():
    losses = _loss_trace(30_000, seed=73)[:, 0]
    # Binary emissions, stationary chain: pi_bad = p_GB / (p_GB + p_BG).
    # Absolute tolerances: 2.5 percentage points for loss, 0.35 steps for burst length.
    expected_loss = 0.08 / (0.08 + 0.25)
    assert abs(losses.mean() - expected_loss) < 0.025
    edges = np.diff(np.r_[False, losses, False].astype(np.int8))
    starts = np.flatnonzero(edges == 1)
    stops = np.flatnonzero(edges == -1)
    complete = (starts > 0) & (stops < len(losses))
    assert abs((stops[complete] - starts[complete]).mean() - 1 / 0.25) < 0.35


def test_delay_delivers_the_original_snapshot_even_after_moving_out_of_range():
    channel = _channel(delay_steps=2)
    coordinates = np.array([1.0, 0.0, 0.0])
    features = np.array([0.5, 1.5])
    sender = _state(
        position=coordinates, features=features, battery=42.0, mission_state=2,
        delegated=True, alive=False, known_rescued_ids={3, 7},
    )
    table = channel.tables[0]
    channel.exchange(0, (_state(), sender))
    coordinates[0] = 20
    features[0] = 99
    assert table.latest(1) is None
    channel.exchange(1, (_state(), _state(20)))
    assert table.latest(1) is None
    channel.exchange(2, (_state(), _state(20)))
    assert table.latest(1) == ReceivedMessage(1, sender, send_step=0, receive_step=2)
    assert table.read(1, "position") == ((1.0, 0.0, 0.0), True)
    assert table.read(1, "velocity") == ((1.0, 0.0, 0.0), True)
    assert table.read(1, "battery") == (42.0, True)
    assert table.read(1, "mission_state") == (2, True)
    assert table.read(1, "delegated") == (True, True)
    assert table.read(1, "alive") == (False, True)
    assert table.read(1, "known_rescued_ids") == (frozenset({3, 7}), True)
    assert table.read(1, "features") == ((0.5, 1.5), True)
    assert table.read(1, "send_step") == (0, True)
    assert table.read(1, "receive_step") == (2, True)
    assert table.age_steps(1, 2) == 2


def test_range_boundary_and_staleness():
    channel = _channel()
    table = channel.tables[0]
    channel.exchange(0, (_state(), _state(10.01)))
    assert table.read(1, "position") == (None, False)
    assert table.age_steps(1, 0) is None
    channel.exchange(1, (_state(), _state(10)))
    assert table.read(1, "position") == ((10.0, 0.0, 0.0), True)
    assert table.age_steps(1, 1) == 0
    channel.exchange(2, (_state(), _state(position=(10, 0, 1))))
    assert table.read(1, "position") == ((10.0, 0.0, 0.0), True)
    assert table.age_steps(1, 2) == 1


def test_newer_send_survives_late_or_duplicate_delivery():
    table = NeighborTable()
    latest = ReceivedMessage(1, _state(7), send_step=4, receive_step=5)
    assert table.receive(latest)
    assert not table.receive(ReceivedMessage(1, _state(3), send_step=2, receive_step=6))
    assert not table.receive(ReceivedMessage(1, _state(6), send_step=4, receive_step=7))
    assert table.latest(1) == latest
    assert table.age_steps(1, 7) == 3


def test_never_received_and_omitted_fields_are_masked():
    channel = _channel()
    table = channel.tables[0]
    assert table.read(1, "battery") == (None, False)
    channel.exchange(0, (_state(), _state(2)))
    assert table.read(1, "battery") == (75.0, True)
    assert table.read(1, "features") == (None, False)
    assert table.read(1, "known_rescued_ids") == (frozenset(), True)
    assert table.read(0, "position") == (None, False)
    channel.exchange(1, (_state(), _state(2, features=(0.0,))))
    assert table.read(1, "features") == ((0.0,), True)
    channel.exchange(2, (_state(), _state(2)))
    assert table.read(1, "features") == (None, False)


def test_exchange_allows_one_hop_per_step_even_at_zero_delay():
    channel = _channel(n=3)
    states = (_state(0, known_rescued_ids={7}), _state(9), _state(18))
    channel.exchange(0, states)
    assert channel.tables[1].read(0, "known_rescued_ids") == (frozenset({7}), True)
    assert channel.tables[2].read(0, "known_rescued_ids") == (None, False)
    assert channel.tables[2].read(1, "known_rescued_ids") == (frozenset(), True)
    with np.testing.assert_raises(ValueError):
        channel.exchange(0, states)
    relay = channel.tables[1].latest(0)
    assert relay is not None
    channel.exchange(1, (states[0], replace(states[1], known_rescued_ids=relay.state.known_rescued_ids), states[2]))
    assert channel.tables[2].read(1, "known_rescued_ids") == (frozenset({7}), True)
