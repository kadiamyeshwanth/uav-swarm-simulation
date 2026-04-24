import torch
import torch.nn as nn
from torch_geometric.nn import GATConv
from torch_geometric.data import Data, Batch
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
import numpy as np

class GNNPolicy(TorchModelV2, nn.Module):
    """
    GATConv-based PPO Policy for Decentralized UAV navigation.
    RLlib's TorchModelV2 interface allows custom PyTorch models in the Ray ecosystem.
    """
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        
        # GNN Encoder Network
        # Node features: 10 params (x,y,z, vx,vy,vz, battery, coverage, search_state, doa_angle)
        # 5 drones total: 1 ego + 4 neighbours
        self.gat1 = GATConv(10, 64)
        self.gat2 = GATConv(64, 128)
        self.elu = nn.ELU()
        
        # Actor Head (Outputs parameters for the action distribution. For Box(4,), it's usually 8 params)
        self.actor = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, num_outputs) # ← CHANGE THIS: RLlib calculates num_outputs based on Action Space
        )
        
        # Critic Head (Outputs 1 scalar for Value Function baseline)
        self.critic = nn.Sequential(
            nn.Linear(128, 64),
            nn.ELU(),
            nn.Linear(64, 1)
        )
        
        # Value placeholder for RLlib to fetch after forward()
        self._value = None

    def forward(self, input_dict, state, seq_lens):
        """
        Unlike standard nn.Module, RLlib passes a batch dictionary.
        input_dict["obs"] contains the batched tensors of shape (Batch_size, 20).
        """
        obs = input_dict["obs"].float()
        batch_size = obs.shape[0]
        device = obs.device
        
        data_list = []
        
        # Dynamically build the graph for each experience in the batch
        for i in range(batch_size):
            # Node 0 (Ego Agent): Full 10 features
            ego_feats = obs[i, 0:10].unsqueeze(0)
            
            # Nodes 1-5 (4 Neighbour Agents): positional data from observation
            # Pad with zeros to match 10 GNN input dimensions
            neighbor_feats = torch.zeros((5, 10), device=device)
            neighbor_feats[:, 0:3] = obs[i, 10:25].view(5, 3)
            
            x = torch.cat([ego_feats, neighbor_feats], dim=0) # Shape: (6, 10)
            
            # Edge construction: Communicate if distance < 50m
            edges = [[0, 0]] # Self-loop
            for j in range(1, 5):
                dist = torch.norm(x[j, 0:3] - x[0, 0:3])
                if dist < 50.0:
                    edges.append([0, j]) # Neighbor to Ego
                    edges.append([j, 0]) # Ego to Neighbor
                    
            edge_index = torch.tensor(edges, dtype=torch.long, device=device).t().contiguous()
            data_list.append(Data(x=x, edge_index=edge_index))
            
        # Group into a single PyG Batch optimized for sparse matrix multiplication
        batch_data = Batch.from_data_list(data_list)
        
        # Forward Pass through GNN
        features = self.gat1(batch_data.x, batch_data.edge_index)
        features = self.elu(features)
        features = self.gat2(features, batch_data.edge_index)
        features = self.elu(features)
        
        # Only extract the Ego node (Node 0) representing THIS drone's local viewpoint
        # Batch index logic: Node 0 is at index 0, 5, 10, ... in the flattened batch_data.x
        ego_indices = torch.arange(0, batch_size * 5, step=5, device=device)
        ego_embeddings = features[ego_indices] # Shape: (Batch_size, 128)
        
        # Action distribution logits
        action_logits = self.actor(ego_embeddings)
        
        # Value baseline computation
        self._value = self.critic(ego_embeddings).squeeze(-1)
        
        return action_logits, state

    def value_function(self):
        """
        RLlib calls this immediately after forward() to get the Critic value for PPO advantage.
        """
        assert self._value is not None, "must call forward() first"
        return self._value
