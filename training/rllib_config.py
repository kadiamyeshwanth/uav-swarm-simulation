"""
RLlib PPO Configuration for 4-Agent Disaster Rescue Swarm

This file demonstrates how to configure Ray RLlib for multi-agent training.

Key concepts:
  1. AlgorithmConfig: Builder pattern for RL training setup
     equivalent to: learning_rate, batch_size, etc. in standard PyTorch
  
  2. MultiAgentRLModule: Tells RLlib how to map agent IDs to policies
     equivalent to: "all 4 drones use the SAME policy network"
  
  3. num_workers=2: Parallel data collection (Windows-safe)
     equivalent to: DataLoader with 2 worker processes collecting rollouts
  
  4. num_gpus=1: Use your RTX 3050 for training
"""

from ray.rllib.algorithms.ppo import PPOConfig
from ray.air import RunConfig, CheckpointConfig
import os

def get_ppo_config(num_iterations: int = 1000) -> PPOConfig:
    """
    Build RLlib PPO config for 4-agent swarm.
    
    Returns:
        PPOConfig object ready for: algo = config.build()
    """
    
    config = (
        PPOConfig()
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ENVIRONMENT SETUP
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .environment(
            env="DisasterEnv",  # Registered in main.py as gym.register(id="DisasterEnv", ...)
            env_config={}  # will be populated by main.py
        )
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # MULTI-AGENT SETUP: Shared Policy Across All 4 Drones
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .multi_agent(
            policies={
                # One policy named "shared_policy" controlled by all 4 agents
                "shared_policy": (None, None, None, {})  # (policy_class, obs_space, action_space, config)
                # RLlib auto-infers from env
            },
            policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: "shared_policy",
            # All agents map to the same policy
        )
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # PPO ALGORITHM HYPERPARAMETERS
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .training(
            learning_rate=3e-4,  # Adam step size
            clip_param=0.2,  # PPO clip parameter (standard)
            entropy_coeff=0.01,  # Encourage exploration
            entropy_coeff_schedule=[
                [0, 0.01],
                [int(num_iterations * 0.8), 0.001],  # Decay entropy in later training
            ],
            train_batch_size=4000,  # Collect 4000 transitions before update
            sgd_minibatch_size=256,  # Gradient step size
            num_sgd_iter=20,  # PPO epochs per training iteration
            gamma=0.99,  # Discount factor
            lambda_=0.95,  # GAE parameter
            use_critic=True,  # Use value function (standard for PPO)
            use_gae=True,  # Generalized Advantage Estimation
            _enable_learner_api=False,  # Use old PPO (more stable on Windows)
        )
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # RESOURCE ALLOCATION (Windows-safe)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .resources(
            num_gpus=1,  # ← Use your RTX 3050
            num_cpus_per_worker=2,
            num_gpus_per_worker=0,  # Workers stay on CPU (only main trains on GPU)
        )
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # ROLLOUT WORKERS (Parallel data collection)
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .rollouts(
            num_rollout_workers=2,  # 2 parallel environments collecting data
            num_envs_per_worker=1,  # 1 env per worker (4-agent env counts as 1)
            rollout_fragment_length=200,  # Fragment size for memory efficiency
            remote_worker_envs=False,  # Envs stay on worker, don't serialize
        )
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # FRAMEWORK
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .framework("torch")
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # DEBUGGING & LOGGING
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .debugging(
            log_level="INFO",
        )
        
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        # FAULT TOLERANCE
        # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        .fault_tolerance(
            recreate_failed_workers=True,
            max_worker_failure_retries=3,
        )
    )
    
    return config


def get_run_config(exp_name: str, checkpoint_dir: str) -> RunConfig:
    """
    Configure logging, checkpointing, and experiment tracking.
    
    Returns:
        air.RunConfig for: algo.fit(run_config=...)
    """
    
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    run_config = RunConfig(
        name=exp_name,
        storage_path=checkpoint_dir,
        checkpoint_config=CheckpointConfig(
            num_to_keep=5,  # Keep last 5 checkpoints
            checkpoint_frequency=10,  # Save every 10 iterations
            checkpoint_at_end=True,
        ),
        stop={"training_iteration": 1000},  # Max 1000 iterations
        progress_reporter=None,  # Use default TensorBoard reporter
    )
    
    return run_config


if __name__ == "__main__":
    # Quick test: print config
    config = get_ppo_config(num_iterations=100)
    print(config.to_dict())
