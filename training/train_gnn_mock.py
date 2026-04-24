"""
GNN Training without AirSim - Mock Environment Mode
Trains the GNN+PPO swarm coordination system using synthetic data.
"""

import sys
import os
import numpy as np
import torch
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unified_gnn_ppo_agent import UnifiedGNNPPOAgent
from results.metrics_logger import MetricsLogger


class MockDisasterEnv:
    """Synthetic disaster environment - no AirSim needed"""
    
    def __init__(self, num_drones=5):
        self.num_drones = num_drones
        self.step_count = 0
    
    def reset(self):
        """Random initial drone positions"""
        obs = np.random.rand(self.num_drones, 9).astype(np.float32)
        obs[:, :3] *= 1000  # Positions in [0, 1000]
        obs[:, 3:6] = (np.random.rand(self.num_drones, 3) - 0.5) * 50  # Velocities
        obs[:, 6] = np.random.rand(self.num_drones)  # Battery [0, 1]
        obs[:, 7:9] = 0  # Status flags
        self.step_count = 0
        return obs
    
    def step(self, actions):
        """Execute actions and return next obs + reward"""
        self.step_count += 1
        
        # Handle actions if it's numpy array with multiple drones
        if isinstance(actions, np.ndarray) and len(actions.shape) > 1:
            actions = actions.flatten()
        elif not isinstance(actions, np.ndarray):
            actions = np.array(actions).flatten()
        
        # Next observation (random + action influence)
        obs = np.random.rand(self.num_drones, 9).astype(np.float32)
        obs[:, :3] *= 1000
        obs[:, 3:6] = (np.random.rand(self.num_drones, 3) - 0.5) * 50
        obs[:, 6] = np.clip(obs[:, 6] - self.step_count * 0.001, 0, 1)  # Battery drain
        
        # Reward: encourage action diversity + moving forward
        reward = float(np.mean(np.abs(actions)) + np.random.randn() * 0.1)
        done = self.step_count >= 800
        info = {}
        
        return obs, reward, done, info


def train_gnn_mock(num_episodes=10, device='cpu'):
    """Train GNN+PPO with mock environment"""
    
    print("[TRAINER] Starting GNN Training (Mock Mode - No AirSim)")
    print(f"[DEVICE] {device}")
    print(f"[EPISODES] {num_episodes}")
    print()
    
    # Initialize
    env = MockDisasterEnv(num_drones=5)
    agent = UnifiedGNNPPOAgent(
        num_drones=5,
        obs_dim=9,
        act_dim=3,
        gnn_hidden=64,
        gnn_heads=4,
        communication_range=300.0,
        device=device
    )
    metrics = MetricsLogger()
    
    total_steps = 0
    episode_rewards = []
    
    # Training loop
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0
        
        for step in range(800):
            # Prepare observations for agent
            obs_list = [obs[i, :] for i in range(5)]
            positions = obs[:, :3]
            rescue_flags = obs[:, 8]  # Last element is rescue flag
            
            # Agent selects actions using GNN
            actions, log_probs, aux = agent.select_action(
                obs_list=obs_list,
                positions=positions,
                rescue_flags=rescue_flags
            )
            
            # Environment step
            obs, reward, done, _ = env.step(actions)
            episode_reward += reward
            agent.rewards.append(reward)
            total_steps += 1
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        
        # Logging
        avg_reward = np.mean(episode_rewards[-10:])
        print(f"[EP {episode+1:3d}] Reward: {episode_reward:7.2f} | Avg(10): {avg_reward:7.2f} | Steps: {total_steps}")
        
        # Save checkpoint periodically
        if (episode + 1) % 5 == 0:
            checkpoint_path = f"checkpoints/gnn_mock_ep_{episode+1}.pth"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'gnn_state': agent.gnn_comm.state_dict(),
                'actor_state': agent.actor.state_dict(),
                'critic_state': agent.critic.state_dict(),
                'episode': episode,
                'reward': episode_reward,
            }, checkpoint_path)
            print(f"  [CHECKPOINT] Saved: {checkpoint_path}")
    
    print("\n[SUCCESS] Training completed!")
    print(f"Final avg reward (last 10 episodes): {np.mean(episode_rewards[-10:]):.2f}")
    return agent


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train GNN swarm in mock environment")
    parser.add_argument('--episodes', type=int, default=200, 
                        help='Number of episodes to train (default: 200, ~30-45 min)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: "cuda" or "cpu" (auto-detects if not set)')
    args = parser.parse_args()
    
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Training for {args.episodes} episodes (~{args.episodes//10 + 5}-{args.episodes//5 + 10} minutes)")
    print(f"Using device: {device}\n")
    train_gnn_mock(num_episodes=args.episodes, device=device)
