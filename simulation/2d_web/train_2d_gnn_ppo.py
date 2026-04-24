"""
2D Swarm Simulation Training with GNN+PPO
Shows algorithm internals in real-time GUI
"""

import sys
import os
import numpy as np
import torch
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.unified_gnn_ppo_agent import UnifiedGNNPPOAgent
from simulation.sim_2d_environment import Sim2DEnvironment
from simulation.sim_2d_gui import run_simulation_with_gui


def train_2d_swarm(num_episodes=50, render=True, device='cpu'):
    """
    Train GNN+PPO swarm in 2D environment with visualization
    
    Args:
        num_episodes: Number of training episodes
        render: Show GUI visualization
        device: 'cpu' or 'cuda'
    """
    
    print("[2D-SWARM] Starting GNN+PPO Training with 2D Visualization")
    print(f"[CONFIG] Episodes: {num_episodes} | Render: {render} | Device: {device}")
    print()
    
    # Initialize 2D environment
    print("[INIT] Creating 2D simulation environment...")
    env = Sim2DEnvironment(
        num_drones=5,
        grid_size=1000,
        comm_range=300
    )
    print(f"  Grid: {env.grid_size}x{env.grid_size}")
    print(f"  Communication Range: {env.comm_range}m")
    print(f"  Rescue Sites: {env.num_rescue_sites}")
    print()
    
    # Initialize GNN+PPO agent
    print("[INIT] Creating UnifiedGNN+PPO agent...")
    agent = UnifiedGNNPPOAgent(
        num_drones=5,
        obs_dim=9,  # ← Fixed: 2D env now outputs 9D (pos, vel, battery, search, doa, lidar)
        act_dim=3,  # [vx, vy, yaw_rate]
        gnn_hidden=64,
        gnn_heads=4,
        communication_range=300.0,
        device=device
    )
    print(f"  GNN Params: {sum(p.numel() for p in agent.gnn_comm.parameters()):,}")
    print(f"  Actor Params: {sum(p.numel() for p in agent.actor.parameters()):,}")
    print(f"  Critic Params: {sum(p.numel() for p in agent.critic.parameters()):,}")
    print()
    
    total_steps = 0
    episode_rewards = []
    episode_rescues = []
    
    print("[TRAINING] Starting episodes...")
    print("=" * 70)
    print(f"{'EP':>4} | {'Reward':>8} | {'Avg(10)':>8} | {'Rescues':>7} | {'Graph Edges':>11} | {'Battery':>7}")
    print("=" * 70)
    
    # Training loop
    for episode in range(num_episodes):
        obs = env.reset()
        episode_reward = 0.0
        episode_rescues_count = 0
        
        for step in range(800):
            # Prepare input for GNN+PPO agent
            obs_list = [obs[i, :] for i in range(5)]
            drone_data = env.get_drone_data()
            positions = np.array([d['pos'] for d in drone_data])
            rescue_flags = np.array([d['in_rescue'] for d in drone_data])
            
            # GNN processes communication graph
            # PPO generates actions
            actions, log_probs, aux = agent.select_action(
                obs_list=obs_list,
                positions=positions,
                rescue_flags=rescue_flags
            )
            
            # Convert to dict for environment
            action_dict = {
                f"Drone{i+1}": actions[i] if isinstance(actions, np.ndarray) else actions
                for i in range(5)
            }
            
            # Step environment
            obs, reward, done, info = env.step(action_dict)
            episode_reward += reward
            episode_rescues_count = info['total_rescues']
            total_steps += 1
            
            if done:
                break
        
        episode_rewards.append(episode_reward)
        episode_rescues.append(episode_rescues_count)
        
        # Print stats
        avg_reward = np.mean(episode_rewards[-10:]) if len(episode_rewards) >= 10 else episode_reward
        graph_edges = len(env.graph_edges)
        avg_battery = info.get('avg_battery', 0.5)
        
        print(f"{episode+1:4d} | {episode_reward:8.2f} | {avg_reward:8.2f} | {episode_rescues_count:7d} | {graph_edges:11d} | {avg_battery:7.1%}")
        
        # Save checkpoint
        if (episode + 1) % 5 == 0:
            checkpoint_path = f"checkpoints/gnn_2d_ep_{episode+1}.pth"
            os.makedirs("checkpoints", exist_ok=True)
            torch.save({
                'gnn_state': agent.gnn_comm.state_dict(),
                'actor_state': agent.actor.state_dict(),
                'critic_state': agent.critic.state_dict(),
                'episode': episode,
                'reward': episode_reward,
                'rescues': episode_rescues_count,
            }, checkpoint_path)
    
    print("=" * 70)
    print(f"\n[SUCCESS] Training completed!")
    print(f"Final Avg Reward (last 10): {np.mean(episode_rewards[-10:]):.2f}")
    print(f"Total Rescues Completed: {sum(episode_rescues)}")
    print(f"Total Steps: {total_steps:,}")
    
    return agent, episode_rewards, episode_rescues


def run_visualization_only(num_episodes=10, load_checkpoint=None):
    """Run with GUI visualization only (inference mode)"""
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Create environment and agent
    env = Sim2DEnvironment(num_drones=5, grid_size=1000, comm_range=300)
    agent = UnifiedGNNPPOAgent(
        num_drones=5, obs_dim=9, act_dim=3,
        gnn_hidden=64, gnn_heads=4, device=device
    )
    
    # Load checkpoint if provided
    if load_checkpoint:
        checkpoint = torch.load(load_checkpoint, weights_only=False)
        agent.gnn_comm.load_state_dict(checkpoint['gnn_state'])
        agent.actor.load_state_dict(checkpoint['actor_state'])
        agent.critic.load_state_dict(checkpoint['critic_state'])
        print(f"[LOADED] Checkpoint from episode {checkpoint['episode']}")
    
    # Run with GUI
    print("\n[GUI] Launching visualization...")
    print("Controls:")
    print("  - Watch the 2D simulation with GNN communication")
    print("  - Right panel shows GNN graph edges and PPO policy metrics")
    print("  - Close window to exit\n")
    
    rewards = run_simulation_with_gui(env, agent, num_episodes=num_episodes, render=True)
    
    return rewards


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="2D Swarm GNN+PPO Simulation")
    parser.add_argument('--episodes', type=int, default=50, 
                        help='Number of episodes (default: 50)')
    parser.add_argument('--render', type=bool, default=True,
                        help='Show GUI visualization (default: True)')
    parser.add_argument('--device', type=str, default=None,
                        help='Device: cuda or cpu (auto-detect if not set)')
    parser.add_argument('--load', type=str, default=None,
                        help='Load checkpoint for inference')
    
    args = parser.parse_args()
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    
    if args.load:
        # Inference mode with visualization
        print(f"[MODE] Inference from checkpoint")
        run_visualization_only(num_episodes=args.episodes, load_checkpoint=args.load)
    else:
        # Training mode with visualization
        print(f"[MODE] Training with GUI visualization")
        agent, rewards, rescues = train_2d_swarm(
            num_episodes=args.episodes,
            render=args.render,
            device=device
        )
