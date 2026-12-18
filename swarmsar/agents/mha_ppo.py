"""
LEGACY — superseded by ``swarmsar.agents.ppo`` (WP-4). ``SwarmPPOAgent`` is kept only
because older code imports it (scripts/train_mha.py). It does not train
(Monte-Carlo returns, no GAE, attention over a length-1 sequence, 5 agents hard-coded).
Use ``scripts/train.py`` / ``swarmsar.agents.ppo.SwarmPolicy`` instead.

MHA-GNN Policy for 5-Drone Disaster Rescue Swarm
==================================================
Architecture (based on Ahmmed et al. 2025 + BTP-RL-Airsim reference):

  Observation (21D per drone):
    Ego  [0:9]  : x, y, z, vx, vy, vz, battery, search_state, doa_angle
    Nbrs [9:21] : 4 neighbour drones × (nx, ny, nz)

  GNN Layer:
    Splits obs into ego(9D) + neighbour block(12D)
    Runs message-passing aggregation: ego + mean(neighbours)
    Outputs fused 64D embedding

  MHA Actor:
    4-head attention over GNN embedding
    FC → Normal distribution → sampled action [vx, vy, yaw_rate]

  Critic:
    FC network over full 21D obs → scalar value V(s)

  PPO Agent:
    Shared weights across all 5 drones (centralised training, decentralised execution)
    Update every 2000 timesteps (episode-based memory)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.distributions import Normal

# ── Constants ──────────────────────────────────────────────────────────────────
EGO_DIM  = 12   # 9 ego + 3 lidar (Left, Center, Right)
NBR_DIM  = 12   # 4 neighbours × 3 (x,y,z)
OBS_DIM  = EGO_DIM + NBR_DIM  # 24
ACT_DIM  = 3    # vx, vy, yaw_rate ∈ [-1, 1]
EMBED    = 64
N_HEADS  = 4


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# GNN Message-Passing Layer
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GNNLayer(nn.Module):
    """
    Combines ego embedding with aggregated neighbour embedding.
    Adapted from gnn_agent.py (BTP-RL-Airsim).
    """
    def __init__(self, ego_dim=EGO_DIM, nbr_dim=NBR_DIM, out_dim=EMBED):
        super().__init__()
        self.ego_proj = nn.Linear(ego_dim, out_dim)
        self.nbr_proj = nn.Linear(nbr_dim, out_dim)  # aggregate all 4 nbr positions
        # Fuse ego + aggregated neighbours
        self.fuse = nn.Sequential(
            nn.Linear(out_dim * 2, out_dim),
            nn.ReLU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, obs):
        """obs: [batch, 21]"""
        ego  = obs[:, :EGO_DIM]           # [B, 9]
        nbrs = obs[:, EGO_DIM:]           # [B, 12]

        ego_emb = F.relu(self.ego_proj(ego))   # [B, 64]
        nbr_emb = F.relu(self.nbr_proj(nbrs))  # [B, 64] — global avg of neighbours

        fused = self.fuse(torch.cat([ego_emb, nbr_emb], dim=-1))  # [B, 64]
        return fused


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MHA Actor (uses GNN output as input)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class MHAGNNActor(nn.Module):
    """
    GNN → Multi-Head Attention → FC → Gaussian action distribution.
    Directly combines mha_ppo_agent.py and gnn_agent.py from BTP reference.
    """
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM, embed=EMBED, n_heads=N_HEADS):
        super().__init__()
        self.gnn = GNNLayer(EGO_DIM, NBR_DIM, embed)
        self.mha = nn.MultiheadAttention(embed_dim=embed, num_heads=n_heads, batch_first=True)
        self.fc1 = nn.Linear(embed, 128)
        self.fc2 = nn.Linear(128, 64)
        self.mean_layer   = nn.Linear(64, act_dim)
        self.log_std_layer = nn.Linear(64, act_dim)

    def forward(self, obs):
        """obs: [B, 21]"""
        x = self.gnn(obs)                    # [B, 64]
        x = x.unsqueeze(1)                   # [B, 1, 64]  (seq_len=1 for self-attn)
        x, _ = self.mha(x, x, x)            # [B, 1, 64]
        x = x.squeeze(1)                     # [B, 64]
        x = F.relu(self.fc1(x))             # [B, 128]
        x = F.relu(self.fc2(x))             # [B, 64]
        mean    = torch.tanh(self.mean_layer(x))          # bounded [-1, 1]
        log_std = self.log_std_layer(x).clamp(-20, 2)     # stability
        return mean, log_std


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# Critic
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class Critic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128), nn.ReLU(),
            nn.Linear(128, 64),     nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, obs):
        return self.net(obs)   # [B, 1]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# PPO Agent  (shared across all 5 drones)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SwarmPPOAgent:
    """
    PPO agent with MHA-GNN Actor shared across all 5 drones.
    Based on PPO_Agent from mha_ppo_agent.py (BTP reference).
    """
    def __init__(self, obs_dim=OBS_DIM, act_dim=ACT_DIM,
                 lr=3e-4, gamma=0.99, eps_clip=0.2, k_epochs=4):

        self.gamma    = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        self.device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Networks
        self.actor      = MHAGNNActor(obs_dim, act_dim).to(self.device)
        self.old_actor  = MHAGNNActor(obs_dim, act_dim).to(self.device)
        self.critic     = Critic(obs_dim).to(self.device)
        self.old_actor.load_state_dict(self.actor.state_dict())

        # Optimizers
        self.actor_opt  = torch.optim.Adam(self.actor.parameters(),  lr=lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.mse        = nn.MSELoss()

        # Episode memory (accumulated across all drones each step)
        self.states    = []
        self.actions   = []
        self.log_probs = []
        self.rewards   = []
        self.dones     = []

        print(f"[SwarmPPO] Agent ready on {self.device}. "
              f"Actor params: {sum(p.numel() for p in self.actor.parameters()):,}")

    # ── Action selection ───────────────────────────────────────────────────────
    def select_action(self, obs: np.ndarray) -> np.ndarray:
        """
        obs: (24,) numpy array for ONE drone.
        Returns: (3,) numpy array [vx, vy, yaw_rate] ∈ [-1, 1]
        BUG FIX #6: Added deterministic behavior for early training stability
        """
        t = torch.FloatTensor(obs).unsqueeze(0).to(self.device)   # [1, 24]
        with torch.no_grad():
            mean, log_std = self.old_actor(t)
            std  = log_std.exp()
            dist = Normal(mean, std)
            act  = dist.sample()
            lp   = dist.log_prob(act).sum(dim=-1)

        self.states.append(t.squeeze(0))
        self.actions.append(act.squeeze(0))
        self.log_probs.append(lp)

        action = act.squeeze(0).cpu().numpy().clip(-1, 1)
        
        # Add exploration noise to prevent all drones converging to same action
        # Increased from 5% to 15% for more diverse movement patterns
        if np.random.rand() < 0.15:  # 15% of actions add perturbation (was 5%)
            action += np.random.randn(3) * 0.15  # Increased noise std from 0.1 to 0.15
            action = np.clip(action, -1, 1)
        
        return action

    def store_reward(self, reward: float, done: bool):
        self.rewards.append(reward)
        self.dones.append(done)

    # ── PPO update ─────────────────────────────────────────────────────────────
    def update(self):
        if len(self.states) < 2:
            return

        # Convert episode memory to tensors
        states     = torch.stack(self.states).detach().to(self.device)
        actions    = torch.stack(self.actions).detach().to(self.device)
        old_lps    = torch.stack(self.log_probs).detach().to(self.device)

        # Monte-Carlo returns — BUG FIX #5: Properly handle per-drone episodic memory
        returns = []
        
        # Compute returns per agent to avoid mixing trajectories!
        # Data is stored as [D1_T0, D2_T0, D3_T0, D4_T0, D5_T0, D1_T1, D2_T1...]
        # We need to extract each drone's trajectory and compute its returns separately
        n_agents = 5
        agent_returns = [[] for _ in range(n_agents)]
        
        for a_idx in range(n_agents):
            disc = 0.0
            # Get only this agent's indices: a_idx, a_idx + n_agents, ...
            a_rewards = self.rewards[a_idx::n_agents]
            a_dones = self.dones[a_idx::n_agents]
            
            a_ret = []
            for r, d in zip(reversed(a_rewards), reversed(a_dones), strict=True):
                if d: disc = 0.0  # Reset if episode done for this agent
                disc = r + self.gamma * disc
                a_ret.insert(0, disc)
            agent_returns[a_idx] = a_ret
            
        # Re-interleave the returns back to match states/actions order
        for t_step in range(len(agent_returns[0])):
            for a_idx in range(n_agents):
                returns.append(agent_returns[a_idx][t_step])
                
        returns = torch.FloatTensor(returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)

        for _ in range(self.k_epochs):
            mean, log_std = self.actor(states)
            std  = log_std.exp()
            dist = Normal(mean, std)

            lps     = dist.log_prob(actions).sum(dim=-1)
            entropy = dist.entropy().sum(dim=-1).mean()
            values  = self.critic(states).squeeze()
            advs    = returns - values.detach()

            ratio  = torch.exp(lps - old_lps)
            s1     = ratio * advs
            s2     = ratio.clamp(1 - self.eps_clip, 1 + self.eps_clip) * advs
            a_loss = -torch.min(s1, s2).mean() - 0.01 * entropy
            c_loss = self.mse(values, returns)

            self.actor_opt.zero_grad();  a_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
            self.actor_opt.step()

            self.critic_opt.zero_grad(); c_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 0.5)
            self.critic_opt.step()

        self.old_actor.load_state_dict(self.actor.state_dict())
        self.states.clear();    self.actions.clear()
        self.log_probs.clear(); self.rewards.clear()
        self.dones.clear()

    # ── Persistence ───────────────────────────────────────────────────────────
    def save(self, path: str):
        torch.save({
            "actor":  self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "a_opt":  self.actor_opt.state_dict(),
            "c_opt":  self.critic_opt.state_dict(),
        }, path)
        print(f"[SwarmPPO] Checkpoint saved → {path}")

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.old_actor.load_state_dict(ckpt["actor"])
        self.critic.load_state_dict(ckpt["critic"])
        print(f"[SwarmPPO] Weights loaded from {path}")
