"""
received.py — what each drone knows in FastEnv ``info_model: received``
=======================================================================

Implements configs/RETRAIN_PROTOCOL.md §2. A drone knows its own state and the newest state
message it has received from each other drone. Nothing here reads another drone's live state
except :meth:`ReceivedTable.exchange`, which *is* the channel: it copies a snapshot of the
sender's state into the receiver's table, for the links that delivered this step.

Small interface on purpose, so another channel implementation can be swapped in:
``exchange(links, snapshot, step)`` fills the table; everything else reads the table.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

NEVER = -10**9
TOKEN_MAX_AGE = 50      # steps: older neighbour tokens are dropped from the policy input
HELPER_MAX_AGE = 25     # steps: older entries are not used to choose helpers
HANDOVER_TIMEOUT = 50   # steps a hand-over request is repeated without an acknowledgement
TOKEN_DIM = 10


class ReceivedTable:
    """Per-receiver table [i, j] of the newest state received by i from j (i != j)."""

    def __init__(self, n: int, n_victims: int):
        self.n, self.v = n, n_victims
        self.step = np.full((n, n), NEVER)
        self.pos = np.zeros((n, n, 3))
        self.vel = np.zeros((n, n, 2))
        self.battery = np.zeros((n, n))
        self.state = np.zeros((n, n))
        self.delegated = np.zeros((n, n), dtype=bool)
        self.busy = np.zeros((n, n), dtype=bool)
        self.accepted = np.full((n, n), -1)
        self.rescues = np.zeros((n, n_victims), dtype=bool)    # rescue events known to drone i
        self.own_rescues = np.zeros((n, n_victims), dtype=bool)

    def exchange(self, links: np.ndarray, snap: Dict[str, np.ndarray], step: int) -> np.ndarray:
        """Deliver one round of state messages. links[i, j]: i received j's message.
        Returns newly[i, v]: rescue events drone i learned about this step."""
        before = self.rescues.copy()
        for i in range(self.n):
            for j in np.flatnonzero(links[i]):
                if i == j:
                    continue
                self.step[i, j] = step
                self.pos[i, j], self.vel[i, j] = snap["pos"][j], snap["vel"][j]
                self.battery[i, j], self.state[i, j] = snap["battery"][j], snap["state"][j]
                self.delegated[i, j], self.busy[i, j] = snap["delegated"][j], snap["busy"][j]
                self.accepted[i, j] = snap["accepted"][j]
                self.rescues[i] |= before[j]      # one hop per step
        return self.rescues & ~before

    def age(self, i: int, j: int, step: int) -> float:
        return float(step - self.step[i, j])

    def rescue_count(self, i: int, own_only: bool) -> int:
        return int((self.own_rescues if own_only else self.rescues)[i].sum())

    def free_candidates(self, i: int, step: int) -> List[int]:
        """Neighbours that, as far as i has heard, are free to help (entries not too old)."""
        return [j for j in range(self.n) if j != i and step - self.step[i, j] <= HELPER_MAX_AGE
                and self.state[i, j] == 0 and not self.delegated[i, j] and not self.busy[i, j]]

    def tokens(self, pos: np.ndarray, step: int) -> Tuple[np.ndarray, np.ndarray]:
        """Policy tokens [N, N-1, TOKEN_DIM] and validity mask, from received content only."""
        n = self.n
        tok = np.zeros((n, n - 1, TOKEN_DIM), dtype=np.float32)
        mask = np.zeros((n, n - 1), dtype=bool)
        for i in range(n):
            for k, j in enumerate([x for x in range(n) if x != i]):
                a = step - self.step[i, j]
                if a > TOKEN_MAX_AGE:
                    continue
                mask[i, k] = True
                tok[i, k] = np.concatenate([
                    (self.pos[i, j] - pos[i]) / 150.0, self.vel[i, j] / 15.0,
                    [self.battery[i, j] / 100.0, self.state[i, j] / 2.0, float(self.delegated[i, j]),
                     float(self.busy[i, j]), a / TOKEN_MAX_AGE]])
        return tok, mask
