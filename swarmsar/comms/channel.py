"""Directed Gilbert-Elliott links and receiver-side neighbour tables."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import dist, isfinite
from numbers import Integral
from typing import Literal, Sequence

import numpy as np


@dataclass(frozen=True, slots=True)
class DroneState:
    """Payload captured before delivery. Vectors use world coordinates in metres."""

    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    battery: float
    mission_state: int
    delegated: bool
    alive: bool
    known_rescued_ids: frozenset[int]
    features: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        # Own immutable copies even if the producer supplies live NumPy arrays.
        for name in ("position", "velocity"):
            vector = tuple(float(value) for value in getattr(self, name))
            if len(vector) != 3 or not all(isfinite(value) for value in vector):
                raise ValueError(f"{name} must have three finite components")
            object.__setattr__(self, name, vector)
        object.__setattr__(self, "known_rescued_ids", frozenset(self.known_rescued_ids))
        if self.features is not None:
            object.__setattr__(self, "features", tuple(float(value) for value in self.features))


@dataclass(frozen=True, slots=True)
class ReceivedMessage:
    sender: int
    state: DroneState
    send_step: int
    receive_step: int

    def __post_init__(self) -> None:
        if not 0 <= self.send_step <= self.receive_step:
            raise ValueError("message steps must satisfy 0 <= send_step <= receive_step")


MessageField = Literal[
    "position", "velocity", "battery", "mission_state", "delegated", "alive",
    "known_rescued_ids", "features", "send_step", "receive_step",
]


class NeighborTable:
    """Latest received snapshot per sender, for one receiving drone."""

    def __init__(self) -> None:
        self._messages: dict[int, ReceivedMessage] = {}

    def receive(self, message: ReceivedMessage) -> bool:
        """Store a newer snapshot. Return False for duplicate or older sends."""
        previous = self._messages.get(message.sender)
        if previous is not None and message.send_step <= previous.send_step:
            return False
        self._messages[message.sender] = message
        return True

    def latest(self, sender: int) -> ReceivedMessage | None:
        return self._messages.get(sender)

    def read(self, sender: int, field: MessageField) -> tuple[object, bool]:
        """Return (value, present). An omitted feature is masked in that snapshot."""
        message = self.latest(sender)
        if message is None:
            return None, False
        source = message if field in ("send_step", "receive_step") else message.state
        value = getattr(source, field)
        return value, value is not None

    def age_steps(self, sender: int, step: int) -> int | None:
        """Age measured from the send step, including time in transit."""
        message = self.latest(sender)
        if message is None:
            return None
        if step < message.receive_step:
            raise ValueError("step precedes the latest receipt")
        return step - message.send_step


class GilbertElliottChannel:
    """One channel per episode, with a Markov chain for each directed link.

    Good-to-bad and bad-to-good probabilities apply once per step, including
    when peers are out of range. Each link starts in its stationary distribution
    (all good if both transition probabilities are zero). The default emissions
    deliver in the good state and drop in the bad state. With positive transition
    probabilities and those defaults, the stationary loss rate is
    p_good_to_bad / (p_good_to_bad + p_bad_to_good), and the mean loss-burst
    length is 1 / p_bad_to_good steps on an always-in-range link.

    A message is eligible when its send-time 3-D distance is within range,
    then arrives at send_step + delay_steps. Range is checked at send time only.
    Drone indices are stable and there are no self-messages. The alive and
    delegated flags are payload fields, so a sender may report a status change.
    """

    def __init__(
        self,
        n_drones: int,
        *,
        seed: int,
        p_good_to_bad: float,
        p_bad_to_good: float,
        range_m: float,
        delay_steps: int = 0,
        loss_good: float = 0.0,
        loss_bad: float = 1.0,
    ) -> None:
        if not isinstance(n_drones, Integral) or n_drones < 1:
            raise ValueError("n_drones must be a positive integer")
        if not isinstance(delay_steps, Integral) or delay_steps < 0:
            raise ValueError("delay_steps must be a nonnegative integer")
        if not isfinite(range_m) or range_m < 0:
            raise ValueError("range_m must be finite and nonnegative")
        if not all(0 <= p <= 1 for p in (p_good_to_bad, p_bad_to_good, loss_good, loss_bad)):
            raise ValueError("transition and loss probabilities must be in [0, 1]")

        self.tables = tuple(NeighborTable() for _ in range(n_drones))
        self._range_m = range_m
        self._delay_steps = int(delay_steps)
        self._p_good_to_bad = p_good_to_bad
        self._p_bad_to_good = p_bad_to_good
        self._loss_good = loss_good
        self._loss_bad = loss_bad
        self._rng = np.random.default_rng(seed)
        self._links = tuple(
            (sender, receiver)
            for sender in range(n_drones)
            for receiver in range(n_drones)
            if sender != receiver
        )
        total = p_good_to_bad + p_bad_to_good
        stationary_bad = p_good_to_bad / total if total else 0.0
        self._bad = self._rng.random(len(self._links)) < stationary_bad
        self._pending: deque[tuple[int, ReceivedMessage]] = deque()
        self._last_step: int | None = None

    def exchange(self, step: int, states: Sequence[DroneState]) -> None:
        """Queue this step's outgoing snapshots, then deliver all packets due.

        Call once per consecutive step, passing snapshots built from knowledge
        available before the exchange. A receipt can only inform a later send,
        even when transport delay is zero.
        """
        if not isinstance(step, Integral) or step < 0:
            raise ValueError("step must be a nonnegative integer")
        step = int(step)
        if self._last_step is not None and step != self._last_step + 1:
            raise ValueError("call exchange once per consecutive step")
        if len(states) != len(self.tables) or any(not isinstance(state, DroneState) for state in states):
            raise ValueError("supply one DroneState snapshot per drone")

        loss = self._rng.random(len(self._links)) < np.where(self._bad, self._loss_bad, self._loss_good)
        for (sender, receiver), dropped in zip(self._links, loss, strict=True):
            state = states[sender]
            if not dropped and dist(state.position, states[receiver].position) <= self._range_m:
                self._pending.append(
                    (receiver, ReceivedMessage(sender, state, step, step + self._delay_steps))
                )

        while self._pending and self._pending[0][1].receive_step == step:
            receiver, message = self._pending.popleft()
            self.tables[receiver].receive(message)

        transition = self._rng.random(len(self._links))
        self._bad = np.where(self._bad, transition >= self._p_bad_to_good, transition < self._p_good_to_bad)
        self._last_step = step
