"""
RLlib ModelV2 Registration for GNN Policy

This file bridges PyTorch GNN → RLlib's ModelV2 interface.

Why ModelV2?
  Standard RLlib expects: model(obs) → (action_logits, critic_value)
  But GNN needs: graph topology from observations
  
  ModelV2 lets us:
  1. Store custom state (graph structure)
  2. Implement forward(input_dict, state, seq_lens) → outputs, new_state
  3. Access context (is_training, device) from RLlib
  
When RLlib calls your model:
  input_dict = {"obs": tensor}
  state = [prev_lstm_state] or [] (we use [])
  seq_lens = [timestep_lengths]
  
  Your model returns:
  (output_logits, critic_value), new_state
"""

import torch
import torch.nn as nn
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override
import logging

from models.gnn_policy import GNNPolicyNetwork, NUM_AGENTS, OBS_DIM

logger = logging.getLogger(__name__)


class GNNModelV2(TorchModelV2, nn.Module):
    """
    RLlib-compatible GNN model wrapper.
    
    Inherits from both:
    - TorchModelV2: RLlib interface (forward, value_function, postprocess_fn)
    - nn.Module: PyTorch standard
    """
    
    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        """
        Initialize model for RLlib.
        
        Args:
            obs_space: gymnasium.spaces.Box (RLlib infers from env)
            action_space: gymnasium.spaces.Box (RLlib infers from env)
            num_outputs: int = action_space.shape[0] (e.g., 4)
            model_config: dict with 'custom_model_config'
            name: str model name
        """
        
        # Initialize parent classes
        nn.Module.__init__(self)
        TorchModelV2.__init__(
            self,
            obs_space,
            action_space,
            num_outputs,
            model_config,
            name,
        )
        
        # Store config
        self._obs_space = obs_space
        self._action_space = action_space
        self._num_outputs = num_outputs
        
        logger.info(f"Initializing GNNModelV2:")
        logger.info(f"  Obs space: {obs_space}")
        logger.info(f"  Action space: {action_space}")
        logger.info(f"  Num outputs: {num_outputs}")
        
        # Build GNN policy network
        self.policy_net = GNNPolicyNetwork(
            obs_dim=OBS_DIM,
            action_dim=num_outputs,
            gnn_out_dim=128,
            hidden_dim=64,
        )
        
        # For RLlib: must declare value_out (critic) dimension
        self._value_out = None
    
    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        """
        RLlib forward pass.
        
        ⚠️ This is DIFFERENT from nn.Module.forward()!
        
        Args:
            input_dict: dict with "obs" key → tensor shape (batch, obs_dim)
            state: list of hidden states (we use [] for stateless policy)
            seq_lens: sequence lengths (for RNNs, we ignore)
        
        Returns:
            action_logits: (batch, num_outputs)
            new_state: state (we return [])
        """
        obs = input_dict["obs"].float()
        
        # Handle observation format:
        # RLlib sends (batch_size, obs_dim) but GNN expects (batch_size * NUM_AGENTS, obs_dim)
        # We'll just process batch-wise and let GNN handle internally
        batch_size = obs.shape[0]
        
        # Ensure batch size is not zero (safety check)
        if batch_size == 0:
            # Return dummy output for empty batch
            action_logits = torch.zeros(0, self.num_outputs, device=obs.device)
            critic_value = torch.zeros(0, 1, device=obs.device)
        else:
            # GNN forward pass
            action_logits, critic_value = self.policy_net(obs)
        
        # Store critic value for value_function() call
        self._value_out = critic_value
        
        # Return logits + state
        return action_logits, []
    
    @override(TorchModelV2)
    def value_function(self):
        """
        Return the current critic value estimate.
        
        RLlib calls this AFTER forward() to get V(s) for GAE:
          advantage = reward + gamma * V(s') - V(s)
        
        Returns:
            tensor: (batch, 1) critic values
        """
        assert self._value_out is not None, "forward() must be called before value_function()"
        return self._value_out.squeeze(-1)  # (B, 1) → (B,)


def build_gnn_model(name: str = "gnn_ppo"):
    """
    Helper to create model config for RLlib.
    
    Usage in RLlib config:
      config.model(
          custom_model="gnn_ppo_v2",
          custom_model_config={...}
      )
    
    Then in main.py:
      from models.rllib_gnn import GNNModelV2
      ModelCatalog.register_custom_model("gnn_ppo_v2", GNNModelV2)
    """
    return {
        "custom_model": name,
        "custom_model_config": {
            "num_heads": 4,  # GATConv heads
            "gnn_hidden_dim": 64,
            "gnn_out_dim": 128,
        }
    }


if __name__ == "__main__":
    # Test ModelV2 wrapper
    print("\n" + "="*70)
    print("🧪 Testing GNNModelV2 (RLlib wrapper)")
    print("="*70 + "\n")
    
    import gymnasium as gym
    
    # Create dummy spaces matching DisasterEnv
    obs_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(20,), dtype='float32')
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype='float32')
    
    # Initialize model
    model = GNNModelV2(
        obs_space=obs_space,
        action_space=action_space,
        num_outputs=4,
        model_config={},
        name="gnn_test",
    )
    
    # Dummy forward pass
    batch_size = 2
    obs = torch.randn(batch_size, 20)
    input_dict = {"obs": obs}
    
    with torch.no_grad():
        action_logits, state = model.forward(input_dict, state=[], seq_lens=None)
        values = model.value_function()
    
    print(f"Forward pass output:")
    print(f"  Action logits: {action_logits.shape} = {action_logits[0]}")
    print(f"  Critic values: {values.shape} = {values[0]}")
    print(f"  State: {state}")
    
    print("\n✓ GNNModelV2 forward pass successful!")
    print("✓ Ready to register with RLlib\n")
