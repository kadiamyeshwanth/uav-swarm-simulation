"""
ppo.py — shared-parameter multi-agent PPO (MAPPO-style) for the SwarmSAR swarm
==============================================================================

Replaces the legacy ``mha_ppo.SwarmPPOAgent`` (Monte-Carlo returns, no GAE,
attention over a length-1 sequence, hard-coded 5 agents) and
``gnn_ppo.UnifiedGNNPPOAgent`` (``update()`` did not update anything and the
graph node features were all zeros).

Policies (one set of weights shared by all drones, N-agnostic, so a policy
trained with 5 drones also runs with 3 or 10):

* ``encoder: gnn``  — GNN-PPO. Node features = each drone's local observation
  (position, velocity, battery, mission state, DoA, coverage-knowledge
  features). 3 dense GAT layers (4 heads); an edge j→i exists only if drone i
  received drone j's packet this step (FastEnv comms channel), edge feature =
  relative position.
* ``encoder: mha``  — MHA-PPO. The drone's own embedding attends (4 heads) over
  its neighbour tokens (relative positions from the observation's neighbour
  block, masked until a packet has been received) plus a learned null token.
  Uses only what the DisasterEnv observation contains, so it can run in AirSim.
* ``encoder: mlp``  — no communication encoder (own features only).

Critic: centralised (CTDE): own features + mean/max over all drones' features +
global state (true coverage, rescued fraction, time left). Used only in training.

PPO: GAE(γ, λ), clipped surrogate (0.2), value loss, entropy bonus (0.01),
several epochs of minibatch SGD, gradient clipping, diagonal Gaussian policy
with a state-independent log-std.
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LOCAL_DIM = 12 + 18   # FastEnv ego (12) + extras (18)
GLOB_DIM = 3
ACT_DIM = 3


def _mlp(i: int, h: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, o), nn.Tanh())


class DenseGAT(nn.Module):
    """Multi-head graph attention on a dense adjacency mask [B, N, N]."""

    def __init__(self, dim: int, heads: int = 4, edge_dim: int = 3):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.e = nn.Linear(edge_dim, dim)
        self.out = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, adj: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        # x [B,N,D], adj [B,N,N] (i receives from j), rel [B,N,N,3] = pos_j - pos_i
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, self.dh)
        e = self.e(rel).view(B, N, N, self.h, self.dh)
        k = self.k(x).view(B, 1, N, self.h, self.dh) + e
        v = self.v(x).view(B, 1, N, self.h, self.dh) + e
        logits = (q.unsqueeze(2) * k).sum(-1) / math.sqrt(self.dh)        # [B,N,N,H]
        logits = logits.masked_fill(~adj.unsqueeze(-1), float("-inf"))
        att = torch.softmax(logits, dim=2)
        msg = (att.unsqueeze(-1) * v).sum(2).reshape(B, N, D)
        return self.norm(x + F.elu(self.out(msg)))


class StarGAT(nn.Module):
    """One attention layer of a drone over its received neighbour tokens (and itself)."""

    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.q, self.k, self.v = (nn.Linear(dim, dim) for _ in range(3))
        self.out, self.norm = nn.Linear(dim, dim), nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, tok: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        # x [B,N,D], tok [B,N,K,D], mask [B,N,K]
        B, N, K, D = tok.shape
        src = torch.cat([x.unsqueeze(2), tok], dim=2)
        m = torch.cat([torch.ones(B, N, 1, dtype=torch.bool, device=x.device), mask], dim=2)
        q = self.q(x).view(B, N, 1, self.h, self.dh)
        k = self.k(src).view(B, N, K + 1, self.h, self.dh)
        v = self.v(src).view(B, N, K + 1, self.h, self.dh)
        logit = (q * k).sum(-1) / math.sqrt(self.dh)
        att = torch.softmax(logit.masked_fill(~m.unsqueeze(-1), float("-inf")), dim=2)
        return self.norm(x + F.elu(self.out((att.unsqueeze(-1) * v).sum(2).reshape(B, N, D))))


class SwarmPolicy(nn.Module):
    def __init__(self, encoder: str = "gnn", hidden: int = 64, gat_layers: int = 3, heads: int = 4,
                 local_dim: int = LOCAL_DIM, glob_dim: int = GLOB_DIM, act_dim: int = ACT_DIM,
                 log_std_init: float = -0.5, tok_dim: int = 0):
        super().__init__()
        self.encoder, self.tok_dim = encoder, tok_dim    # tok_dim > 0: info_model "received"
        self.inp = _mlp(local_dim, hidden, hidden)
        if encoder == "gnn":
            if tok_dim:
                self.tok = _mlp(tok_dim, hidden, hidden)
                self.gat = nn.ModuleList([StarGAT(hidden, heads) for _ in range(gat_layers)])
            else:
                self.gat = nn.ModuleList([DenseGAT(hidden, heads) for _ in range(gat_layers)])
        elif encoder == "mha":
            self.tok = _mlp(tok_dim or 3, hidden, hidden)
            self.null = nn.Parameter(torch.zeros(1, 1, hidden))
            self.mha = nn.MultiheadAttention(hidden, heads, batch_first=True)
            self.fuse = _mlp(2 * hidden, hidden, hidden)
        elif encoder != "mlp":
            raise ValueError(f"unknown encoder {encoder!r}")
        self.pi = nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, act_dim))
        nn.init.orthogonal_(self.pi[-1].weight, 0.01)
        nn.init.zeros_(self.pi[-1].bias)
        self.log_std = nn.Parameter(torch.full((act_dim,), log_std_init))
        self.v = nn.Sequential(nn.Linear(3 * local_dim + glob_dim, 128), nn.Tanh(),
                               nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 1))

    # ── Actor ─────────────────────────────────────────────────────────────────
    def embed(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        local = b["local"]                                   # [B,N,F]
        h = self.inp(local)
        if self.tok_dim and self.encoder == "gnn":
            t = self.tok(b["tok"])
            for layer in self.gat:
                h = layer(h, t, b["tok_mask"])
        elif self.encoder == "gnn":
            pos = local[..., 0:3]
            rel = pos.unsqueeze(1) - pos.unsqueeze(2)        # [B,N(i),N(j),3] = pos_j - pos_i
            adj = b["adj"]
            for layer in self.gat:
                h = layer(h, adj, rel)
        elif self.encoder == "mha":
            B, N, D = h.shape
            tok = self.tok(b["tok"] if self.tok_dim else b["nbr_rel"])   # [B,N,N-1,D]
            tok = torch.cat([self.null.expand(B, N, 1, D), tok], dim=2).reshape(B * N, -1, D)
            mask = torch.cat([torch.ones(B, N, 1, dtype=torch.bool, device=h.device),
                              b["tok_mask"] if self.tok_dim else b["nbr_mask"]], dim=2)
            att, _ = self.mha(h.reshape(B * N, 1, D), tok, tok, key_padding_mask=~mask.reshape(B * N, -1))
            h = self.fuse(torch.cat([h, att.reshape(B, N, D)], dim=-1))
        return h

    def dist(self, b: Dict[str, torch.Tensor]) -> torch.distributions.Normal:
        mean = self.pi(self.embed(b))
        # clamp: the yaw dimension has no effect in FastEnv, so the entropy bonus alone would grow its std
        return torch.distributions.Normal(mean, self.log_std.clamp(-3.0, 0.5).exp().expand_as(mean))

    # ── Centralised critic ────────────────────────────────────────────────────
    def value(self, b: Dict[str, torch.Tensor]) -> torch.Tensor:
        local = b["local"]
        N = local.shape[1]
        mean = local.mean(1, keepdim=True).expand(-1, N, -1)
        mx = local.max(1, keepdim=True).values.expand(-1, N, -1)
        return self.v(torch.cat([local, mean, mx, b["glob"]], dim=-1)).squeeze(-1)   # [B,N]


def to_torch(inputs: list, device="cpu") -> Dict[str, torch.Tensor]:
    """Stack a list of FastEnv.policy_inputs() dicts into a batch."""
    out = {}
    for k in inputs[0]:
        arr = np.stack([x[k] for x in inputs])
        out[k] = torch.as_tensor(arr, device=device)
    return out


class PPOTrainer:
    def __init__(self, policy: SwarmPolicy, lr: float = 3e-4, gamma: float = 0.99, lam: float = 0.95,
                 clip: float = 0.2, ent_coef: float = 0.01, vf_coef: float = 0.5, epochs: int = 4,
                 minibatches: int = 4, max_grad_norm: float = 0.5):
        self.policy = policy
        self.opt = torch.optim.Adam(policy.parameters(), lr=lr, eps=1e-5)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.ent_coef, self.vf_coef = ent_coef, vf_coef
        self.epochs, self.minibatches, self.max_grad_norm = epochs, minibatches, max_grad_norm

    @torch.no_grad()
    def act(self, b: Dict[str, torch.Tensor], deterministic: bool = False):
        d = self.policy.dist(b)
        a = d.mean if deterministic else d.sample()
        return a, d.log_prob(a).sum(-1), self.policy.value(b)

    def gae(self, rew, val, done, last_val):
        """rew/val [T,E,N], done [T,E] (episode ended after step t), last_val [E,N]."""
        T = rew.shape[0]
        adv = torch.zeros_like(rew)
        last = torch.zeros_like(last_val)
        for t in reversed(range(T)):
            nv = last_val if t == T - 1 else val[t + 1]
            nonterm = (1.0 - done[t]).unsqueeze(-1)
            delta = rew[t] + self.gamma * nv * nonterm - val[t]
            last = delta + self.gamma * self.lam * nonterm * last
            adv[t] = last
        return adv, adv + val

    def update(self, batch: Dict[str, torch.Tensor], act, logp, adv, ret) -> Dict[str, float]:
        """All tensors flattened over (T·E): batch[k] [S,N,...], act [S,N,3], logp/adv/ret [S,N]."""
        S = act.shape[0]
        idx_all = np.arange(S)
        mb = max(1, S // self.minibatches)
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_frac": []}
        for _ in range(self.epochs):
            np.random.shuffle(idx_all)
            for s in range(0, S, mb):
                idx = torch.as_tensor(idx_all[s:s + mb])
                b = {k: v[idx] for k, v in batch.items()}
                d = self.policy.dist(b)
                lp = d.log_prob(act[idx]).sum(-1)
                ratio = torch.exp(lp - logp[idx])
                a = adv[idx]
                a = (a - a.mean()) / (a.std() + 1e-8)
                pl = -torch.min(ratio * a, ratio.clamp(1 - self.clip, 1 + self.clip) * a).mean()
                v = self.policy.value(b)
                vl = F.mse_loss(v, ret[idx])
                ent = d.entropy().sum(-1).mean()
                loss = pl + self.vf_coef * vl - self.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.opt.step()
                with torch.no_grad():
                    stats["policy_loss"].append(pl.item())
                    stats["value_loss"].append(vl.item())
                    stats["entropy"].append(ent.item())
                    stats["approx_kl"].append(((ratio - 1) - torch.log(ratio)).mean().item())
                    stats["clip_frac"].append(((ratio - 1).abs() > self.clip).float().mean().item())
        return {k: float(np.mean(v)) for k, v in stats.items()}


def save_checkpoint(path, policy: SwarmPolicy, policy_kwargs: dict, extra: Optional[dict] = None) -> None:
    torch.save({"state_dict": policy.state_dict(), "policy_kwargs": policy_kwargs, **(extra or {})}, path)


def load_policy(path, device="cpu") -> SwarmPolicy:
    ck = torch.load(path, map_location=device, weights_only=False)
    pol = SwarmPolicy(**ck["policy_kwargs"])
    pol.load_state_dict(ck["state_dict"])
    pol.eval()
    return pol
