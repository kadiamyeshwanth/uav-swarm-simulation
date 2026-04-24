import sys
import os
import time
import numpy as np
import torch
from datetime import datetime

# Add root directory to sys.path to resolve module imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from envs.disaster_env import DisasterEnv
from models.mha_gnn_policy import SwarmPPOAgent
from results.metrics_logger import MetricsLogger

def train():
    os.makedirs(os.path.abspath("checkpoints"), exist_ok=True)
    os.makedirs(os.path.abspath("logs"), exist_ok=True)

    print("=" * 70)
    print("MHA-GNN-PPO UAV SWARM TRAINING")
    print("=" * 70)
    print("\nInitializing Environment...")
    env = DisasterEnv()
    
    agent = SwarmPPOAgent(
        obs_dim=24,  # Updated for Lidar (9 ego + 3 lidar + 12 nbrs)
        act_dim=3,
        lr=3e-4,
        gamma=0.99,
        eps_clip=0.2,
        k_epochs=4
    )

    logger = MetricsLogger()
    total_timesteps = 0
    best_reward = -float('inf')
    episode_rewards = []
    
    # Try loading existing checkpoint
    ckpt_path = os.path.abspath("checkpoints/best_model.pth")
    if os.path.exists(ckpt_path):
        try:
            agent.load(ckpt_path)
            print(f"Loaded existing checkpoint from {ckpt_path}")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.abspath(f"logs/training_log_{timestamp}.txt")
    with open(log_file, 'w') as f:
        f.write("Episode,Timesteps,Avg_Total_Reward,Success,Rescues\n")

    print("\n" + "=" * 70)
    print("Starting Training Loop...")
    print("=" * 70)

    for episode in range(1, 1001):
        env.set_curriculum(episode)
        obs_dict = env.reset()
        ep_rewards = {d: 0.0 for d in env.drone_ids}
        ep_timesteps = 0
        rescues_this_ep = 0

        # Each episode uses env.max_steps (800 steps for better coverage)
        for t in range(env.max_steps):
            ep_timesteps += 1
            
            # 1. Gather actions for each drone
            actions = {}
            for drone in env.drone_ids:
                total_timesteps += 1
                actions[drone] = agent.select_action(obs_dict[drone])
            
            # 2. Step the environment
            next_obs_dict, rewards, dones, infos = env.step(actions)
            
            # 3. Store rewards back in the agent
            for drone in env.drone_ids:
                agent.store_reward(rewards[drone], dones[drone])
                ep_rewards[drone] += rewards[drone]
                if infos.get(drone, {}).get("rescue", False):
                    rescues_this_ep += 1

            obs_dict = next_obs_dict

            # 4. PPO Update — every 300 env steps (when episode ends or at key intervals)
            if ep_timesteps % 300 == 0:
                print(f"  [TRAINING] Updating PPO policy (ep {episode}, step {ep_timesteps})...")
                agent.update()

            if dones["__all__"]:
                break
        
        # Log episode metrics
        avg_ep_reward = np.mean(list(ep_rewards.values()))
        episode_rewards.append(avg_ep_reward)
        avg_100_reward = np.mean(episode_rewards[-100:])

        # Assuming Drone1 info represents average coverage/batt
        final_info = infos[env.drone_ids[0]]
        
        logger.log_step(
            ep=episode,
            reward=avg_ep_reward,
            coverage=final_info.get("coverage", 0.0),
            rescues=rescues_this_ep
        )

        with open(log_file, 'a') as f:
            f.write(f"{episode},{total_timesteps},{avg_ep_reward:.2f},{rescues_this_ep > 0},{rescues_this_ep}\n")

        print(f"Ep {episode:4d} | Steps: {ep_timesteps:3d} | Avg Rwd: {avg_ep_reward:7.1f} | Avg(100): {avg_100_reward:7.1f} | Rescues: {rescues_this_ep}")
        print(f"        └─ Batt: {final_info.get('battery', 0.0):5.1f}% | Dist: {final_info.get('dist', 0.0):6.1f}m")

        if avg_ep_reward > best_reward:
            best_reward = avg_ep_reward
            agent.save(ckpt_path)
            print(f"        ★ New best model saved! Reward: {best_reward:.1f}")

        if episode % 10 == 0:
            agent.save(os.path.abspath(f"checkpoints/mha_ppo_ep_{episode}.pth"))
            logger.plot_metrics()

    env.client.enableApiControl(False)
    print("Training complete.")

if __name__ == "__main__":
    try:
        train()
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
