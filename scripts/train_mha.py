"""Train the MHA-PPO agent (SwarmPPOAgent) in AirSim.

Legacy trainer kept until WP-4 replaces it with the GNN-PPO / MAPPO trainer.
Outputs go to <output root>/training and <output root>/checkpoints.

    python scripts/train_mha.py --episodes 100
"""
import argparse
import os
from datetime import datetime

import numpy as np

from swarmsar import paths
from swarmsar.agents.mha_ppo import SwarmPPOAgent
from swarmsar.env.disaster_env import DisasterEnv
from swarmsar.reporting.metrics_logger import MetricsLogger


def train(num_episodes: int = 1000, resume: bool = False):
    ckpt_dir = paths.checkpoints_dir()
    train_dir = paths.training_dir()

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
    ckpt_path = str(ckpt_dir / "mha_ppo_best.pth")
    if resume and os.path.exists(ckpt_path):
        try:
            agent.load(ckpt_path)
            print(f"Loaded existing checkpoint from {ckpt_path}")
        except Exception as e:
            print(f"Could not load checkpoint: {e}")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = str(train_dir / f"training_log_{timestamp}.csv")
    with open(log_file, 'w') as f:
        f.write("Episode,Timesteps,Avg_Total_Reward,Success,Rescues\n")

    print("\n" + "=" * 70)
    print("Starting Training Loop...")
    print("=" * 70)

    for episode in range(1, num_episodes + 1):
        env.set_curriculum(episode)
        obs_dict = env.reset()
        ep_rewards = {d: 0.0 for d in env.drone_ids}
        ep_timesteps = 0
        rescues_this_ep = 0

        for _t in range(env.max_steps):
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
            agent.save(str(ckpt_dir / f"mha_ppo_ep_{episode}.pth"))
            logger.plot_metrics()

    env.close()
    print("Training complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--resume", action="store_true", help="load mha_ppo_best.pth first")
    args = parser.parse_args()
    try:
        train(args.episodes, args.resume)
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user!")
    except Exception as e:
        print(f"\n\nError during training: {e}")
        import traceback
        traceback.print_exc()
