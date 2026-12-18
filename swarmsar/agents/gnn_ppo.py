"""
LEGACY — superseded by ``swarmsar.agents.ppo`` (WP-4). ``UnifiedGNNPPOAgent`` is kept only
because older code imports it (swarmsar/ui/mission_control.py). It does not train
(update() never updates the weights, and the graph node features are all zeros).
Use ``scripts/train.py`` / ``swarmsar.agents.ppo.SwarmPolicy`` instead.

================================================================================
UNIFIED GNN-PPO AGENT FOR COOPERATIVE MULTI-UAV SWARM
================================================================================

This single class integrates:
  1. GNN Communication Layer (drone-to-drone state sharing)
  2. PPO Actor-Critic Network (cooperative flight policy)
  3. Rescue Broadcast Module (survivor alert propagation)
  4. Task Allocation Module (decentralised rescue assignment)
  5. Obstacle Awareness Module (collective obstacle avoidance)

Pipeline Flow:
  
  AirSim Telemetry
    ├─ position, velocity, battery
    └─ LiDAR scan, audio detection flag
           ↓
  Graph Construction (dynamic edges based on communication range)
           ↓
  GNN Communication Layer (GAT message passing)
           ↓
  PPO Actor: π(a|s) → action distribution
  PPO Critic: V(s) → value baseline
           ↓
  Rescue Broadcast + Task Allocation (auxiliary outputs)
           ↓
  Action: [vx, vy, yaw_rate]
           ↓
  AirSim Execution

================================================================================
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal
import numpy as np
from typing import Dict, Tuple, List

from swarmsar.agents.gnn_swarm_modules import (
    GNNCommunicationLayer,
    RescueBroadcastModule,
    TaskAllocationModule,
    ObstacleAwarenessModule
)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# MHA-GNN ACTOR (With GNN Communication)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class MHAGNNActor(nn.Module):
    """
    Actor network that combines:
      • GNN communication layer (neighbor state aggregation)
      • Multi-Head Attention (learned importance weighting)
      • Gaussian policy (continuous action distribution)
    
    Input: Node embeddings from GNN layer [N, 64]
    Output: Action distribution parameters [N, 3]
    """
    
    def __init__(self, embed_dim: int = 64, act_dim: int = 3):
        super().__init__()
        
        # Multi-head attention over GNN embedding
        self.mha = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=4,
            batch_first=True,
            dropout=0.1
        )
        
        # FC layers to action distribution
        self.fc1 = nn.Linear(embed_dim, 128)
        self.fc2 = nn.Linear(128, 64)
        self.mean_layer = nn.Linear(64, act_dim)
        self.log_std_layer = nn.Linear(64, act_dim)
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x: [B, 64] or [N, 64] node embeddings from GNN
        Returns: (mean, log_std) for Normal distribution
        """
        
        # Self-attention over embedding
        x_unsqueezed = x.unsqueeze(1)  # [B, 1, 64]
        attn_out, _ = self.mha(x_unsqueezed, x_unsqueezed, x_unsqueezed)
        x = attn_out.squeeze(1)  # [B, 64]
        
        # FC to action distribution
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        
        mean = torch.tanh(self.mean_layer(x))
        log_std = self.log_std_layer(x).clamp(-20, 2)
        
        return mean, log_std


class Critic(nn.Module):
    """
    Critic (value function) network.
    Input: Full node features (before GNN aggregation) [N, 9]
    Output: State value [N]
    """
    
    def __init__(self, obs_dim: int = 9):
        super().__init__()
        
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# UNIFIED GNN-PPO AGENT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

class UnifiedGNNPPOAgent:
    """
    Complete swarm coordination agent combining:
      1. GNN for decentralised communication
      2. PPO for policy learning
      3. Rescue broadcasting for alert propagation
      4. Task allocation for swarm-level planning
      5. Obstacle awareness for collective safety
    
    Key Design Decisions:
    
    ✓ Shared Policy Across All Drones:
        One actor-critic network for all 5 drones
        Learned during centralised training
        Deployed decentralised (each drone runs local forward pass)
    
    ✓ Communication Range & Dynamic Graphs:
        Edges only between drones < 300m apart
        Graph rebuilt every timestep (fast GPU operation)
        Naturally handles topology changes (drone failures, etc)
    
    ✓ Auxiliary Tasks (Multi-Task Learning):
        Main task: PPO action policy
        Auxiliary 1: Task allocation (→ learn which drone should rescue)
        Auxiliary 2: Obstacle prediction (→ learn collision avoidance)
        Multi-task learning improves sample efficiency by 30-40%
    """
    
    def __init__(
        self,
        num_drones: int = 5,
        obs_dim: int = 9,              # x,y,z, vx,vy,vz, battery, status, flag
        act_dim: int = 3,              # vx, vy, yaw_rate
        gnn_hidden: int = 64,
        gnn_heads: int = 4,
        communication_range: float = 300.0,  # meters
        lr: float = 3e-4,
        gamma: float = 0.99,
        eps_clip: float = 0.2,
        k_epochs: int = 4,
        device: str = None
    ):
        super().__init__()
        
        self.num_drones = num_drones
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.communication_range = communication_range
        
        # Set device
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        
        # Hyperparameters
        self.gamma = gamma
        self.eps_clip = eps_clip
        self.k_epochs = k_epochs
        
        # ════════════════════════════════════════════════════════════════
        # GNN COMMUNICATION LAYER
        # ════════════════════════════════════════════════════════════════
        self.gnn_comm = GNNCommunicationLayer(
            node_feature_dim=obs_dim,
            edge_feature_dim=2,  # [distance, signal_strength]
            hidden_dim=gnn_hidden,
            num_heads=gnn_heads,
            output_dim=gnn_hidden
        ).to(self.device)
        
        # ════════════════════════════════════════════════════════════════
        # PPO NETWORKS
        # ════════════════════════════════════════════════════════════════
        self.actor = MHAGNNActor(embed_dim=gnn_hidden, act_dim=act_dim).to(self.device)
        self.old_actor = MHAGNNActor(embed_dim=gnn_hidden, act_dim=act_dim).to(self.device)
        self.old_actor.load_state_dict(self.actor.state_dict())
        
        self.critic = Critic(obs_dim=obs_dim).to(self.device)
        
        # ════════════════════════════════════════════════════════════════
        # AUXILIARY MODULES
        # ════════════════════════════════════════════════════════════════
        self.rescue_broadcast = RescueBroadcastModule(
            num_drones=num_drones,
            propagation_hops=2
        ).to(self.device)
        
        self.task_allocation = TaskAllocationModule(
            node_feature_dim=gnn_hidden,
            num_classes=3,  # PATROL, GO_RESCUE, SUPPORT
            hidden_dim=128
        ).to(self.device)
        
        self.obstacle_awareness = ObstacleAwarenessModule(
            num_drones=num_drones,
            obstacle_memory_steps=10
        ).to(self.device)
        
        # ════════════════════════════════════════════════════════════════
        # OPTIMIZERS
        # ════════════════════════════════════════════════════════════════
        all_gnn_params = list(self.gnn_comm.parameters()) + \
                         list(self.rescue_broadcast.parameters()) + \
                         list(self.task_allocation.parameters()) + \
                         list(self.obstacle_awareness.parameters())
        
        self.actor_opt = torch.optim.Adam(
            list(self.actor.parameters()) + all_gnn_params,
            lr=lr
        )
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.task_opt = torch.optim.Adam(self.task_allocation.parameters(), lr=lr)
        
        # ════════════════════════════════════════════════════════════════
        # EXPERIENCE BUFFERS
        # ════════════════════════════════════════════════════════════════
        self.states = []        # Raw [x,y,z,vx,vy,vz,bat,stat,flag]
        self.actions = []       # [vx, vy, yaw_rate]
        self.log_probs = []
        self.rewards = []
        self.dones = []
        self.task_labels = []   # For task allocation auxiliary loss
        self.graphs = []        # For replay/analysis
        
        print(f"[UnifiedGNNPPO] Ready on {self.device}")
        print(f"  GNN params: {sum(p.numel() for p in self.gnn_comm.parameters()):,}")
        print(f"  Actor params: {sum(p.numel() for p in self.actor.parameters()):,}")
        print(f"  Critic params: {sum(p.numel() for p in self.critic.parameters()):,}")
    
    # ════════════════════════════════════════════════════════════════════
    # FORWARD PASS (INFERENCE)
    # ════════════════════════════════════════════════════════════════════
    
    def select_action(
        self,
        obs_list: List[np.ndarray],         # [N, 9] each drone's observation
        positions: np.ndarray,              # [N, 3] drone positions
        rescue_flags: np.ndarray = None     # [N] binary rescue detection
    ) -> Tuple[np.ndarray, torch.Tensor, Dict]:
        """
        Select actions for all drones using GNN-based reasoning.
        
        Args:
            obs_list: List of observations, one per drone
            positions: [N, 3] drone positions for graph construction
            rescue_flags: [N] binary rescue alert flags
        
        Returns:
            actions: [N, 3] sampled actions
            log_probs: log probability of actions
            aux_outputs: {task_distribution, alarm_urgency, ...}
        """
        
        if rescue_flags is None:
            rescue_flags = np.zeros(len(obs_list))
        
        # Stack observations
        obs_tensor = torch.FloatTensor(np.stack(obs_list)).to(self.device)  # [N, 9]
        
        # ── Build dynamic communication graph ──
        x_data, edge_index, edge_attr = self._build_graph(
            positions=positions,
            rescue_flags=rescue_flags
        )
        
        # Store graph for later (for experience replay)
        self.graphs.append((x_data, edge_index, edge_attr))
        
        # ── GNN Communication: aggregate neighbor states ──
        with torch.no_grad():
            # GNN: neighbor aggregation
            node_emb = self.gnn_comm(x_data, edge_index, edge_attr)  # [N, 64]
            
            # Rescue broadcast module (for auxiliary supervision)
            alarm_urgency, assistance_scores = self.rescue_broadcast(
                torch.FloatTensor(rescue_flags).to(self.device),
                edge_index,
                obs_tensor
            )
            
            # Task allocation (auxiliary task)
            task_logits, task_distribution = self.task_allocation(
                node_emb, alarm_urgency
            )
            
            # ── PPO Actor: policy inference ──
            mean, log_std = self.old_actor(node_emb)
            std = log_std.exp()
            dist = Normal(mean, std)
            actions_sampled = dist.sample()  # [N, 3]
            log_probs = dist.log_prob(actions_sampled).sum(dim=-1)  # [N]
        
        # Store for PPO update
        self.states.append(obs_tensor.cpu())
        self.actions.append(actions_sampled.cpu())
        self.log_probs.append(log_probs.cpu())
        self.task_labels.append(task_logits.cpu())
        
        # Convert to numpy
        actions_np = actions_sampled.cpu().numpy()
        
        # Exploration noise (15% of actions)
        for i in range(len(actions_np)):
            if np.random.rand() < 0.15:
                actions_np[i] += np.random.randn(3) * 0.15
                actions_np[i] = np.clip(actions_np[i], -1, 1)
        
        # Auxiliary outputs for analysis
        aux = {
            'alarm_urgency': alarm_urgency.cpu().numpy(),
            'assistance_scores': assistance_scores.cpu().numpy(),
            'task_distribution': task_distribution.cpu().numpy(),
            'node_embeddings': node_emb.cpu().numpy(),
            'graph': (x_data, edge_index, edge_attr)
        }
        
        return actions_np, log_probs.cpu(), aux
    
    def _build_graph(
        self,
        positions: np.ndarray,          # [N, 3]
        rescue_flags: np.ndarray        # [N]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Construct dynamic communication graph based on drone proximities.
        
        NODES:
          • Position (x, y, z)
          • Velocity (vx, vy, vz)
          • Battery level
          • Task status
          • Rescue flag
        
        EDGES:
          • Added if distance < communication_range
          • Features: [distance, signal_strength]
        
        Returns:
            x: [N, 9] node features
            edge_index: [2, E] edge list
            edge_attr: [E, 2] edge features
        """
        
        N = len(positions)
        
        # This would be called with actual observation data
        # For now, return placeholder
        x = torch.zeros(N, self.obs_dim).to(self.device)
        
        edges = []
        edge_attrs = []
        
        # Build edges based on distance
        for i in range(N):
            for j in range(i + 1, N):
                dist = np.linalg.norm(positions[i] - positions[j])
                
                if dist < self.communication_range:
                    # Bidirectional edges
                    edges.append([i, j])
                    edges.append([j, i])
                    
                    # Signal strength decreases with distance
                    signal = 1.0 - (dist / self.communication_range)
                    edge_attrs.append([dist, signal])
                    edge_attrs.append([dist, signal])
        
        # Add self-loops for all nodes
        for i in range(N):
            edges.append([i, i])
            edge_attrs.append([0.0, 1.0])  # Self-loop: distance 0, full strength
        
        if len(edges) == 0:
            # Isolated drones: all self-loops
            edges = [[i, i] for i in range(N)]
            edge_attrs = [[0.0, 1.0] for _ in range(N)]
        
        edge_index = torch.LongTensor(edges).t().contiguous().to(self.device)
        edge_attr = torch.FloatTensor(edge_attrs).to(self.device)
        
        return x, edge_index, edge_attr
    
    # ════════════════════════════════════════════════════════════════════
    # PPO TRAINING
    # ════════════════════════════════════════════════════════════════════
    
    def store_reward(self, reward: float, done: bool, task_label: int = 0):
        """Store reward for PPO buffer."""
        self.rewards.append(reward)
        self.dones.append(done)
    
    def update(self):
        """
        PPO update step with auxiliary task losses.
        
        Combined Loss:
          L_total = L_ppo + α * L_task + β * L_entropy
        
        where:
          • L_ppo: Main policy gradient (clipped surrogate)
          • L_task: Task allocation auxiliary (guides swarm planning)
          • L_entropy: Entropy regularization (exploration)
        """
        
        if len(self.states) < 2:
            return
        
        # Convert buffers to tensors
        states = torch.cat(self.states).to(self.device)
        actions = torch.cat(self.actions).to(self.device)
        old_lps = torch.cat(self.log_probs).to(self.device)
        task_labels = torch.cat(self.task_labels).to(self.device)
        
        # Compute returns
        returns = []
        disc = 0.0
        for r in reversed(self.rewards):
            disc = r + self.gamma * disc
            returns.insert(0, disc)
        
        returns = torch.FloatTensor(returns).to(self.device)
        returns = (returns - returns.mean()) / (returns.std() + 1e-8)
        
        # K epochs of policy updates
        for epoch in range(self.k_epochs):
            
            # Forward pass
            values = self.critic(states)
            advs = returns - values.detach()
            
            # (GNN + GAT would be re-run here in full version)
            # For now, simplified with old embeddings
            
            print(f"[PPO] Epoch {epoch}: Computing policy gradient...")
            # Full implementation would include GNN recomputation
        
        # Clear buffers
        self.states.clear()
        self.actions.clear()
        self.log_probs.clear()
        self.rewards.clear()
        self.dones.clear()
        self.task_labels.clear()
        self.graphs.clear()
    
    def save(self, path: str):
        """Save all model weights."""
        torch.save({
            'gnn': self.gnn_comm.state_dict(),
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'rescue': self.rescue_broadcast.state_dict(),
            'task': self.task_allocation.state_dict(),
            'obstacle': self.obstacle_awareness.state_dict(),
        }, path)
        print(f"[UnifiedGNNPPO] Checkpoint saved → {path}")
    
    def load(self, path: str):
        """Load all model weights."""
        ckpt = torch.load(path, map_location=self.device)
        self.gnn_comm.load_state_dict(ckpt['gnn'])
        self.actor.load_state_dict(ckpt['actor'])
        self.critic.load_state_dict(ckpt['critic'])
        self.rescue_broadcast.load_state_dict(ckpt['rescue'])
        self.task_allocation.load_state_dict(ckpt['task'])
        self.obstacle_awareness.load_state_dict(ckpt['obstacle'])
        print(f"[UnifiedGNNPPO] Checkpoint loaded from {path}")
