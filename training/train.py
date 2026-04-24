import sys
import os

# Add root project directory to sys.path so we can import envs/ and models/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from ray.rllib.models import ModelCatalog
from ray.rllib.algorithms.callbacks import DefaultCallbacks
import ray

# Workarounds for Ray on Windows
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from envs.disaster_env import DisasterEnv
from models.gnn_policy import GNNPolicy
from results.metrics_logger import MetricsLogger

class DisasterCallbacks(DefaultCallbacks):
    """
    Extracts custom metrics from environment info dictionaries
    and logs them to TensorBoard automatically.
    """
    def on_episode_end(self, *, worker, base_env, policies, episode, env_index, **kwargs):
        # Grab info from drone_0 as representative for the shared map metrics
        infos = episode.last_info_for("Drone1")
        if infos and "coverage" in infos:
            episode.custom_metrics["coverage"] = infos["coverage"]
        
        # We will add rescue tracking in Phase 3
        episode.custom_metrics["rescues"] = 0.0

if __name__ == "__main__":
    # Windows Terminal JobObject workaround! 
    # VSCode and some PowerShells lock processes into Job Objects. Ray tries to make a new one and crashes.
    import ray._private.utils
    ray._private.utils.set_kill_child_on_death_win32 = lambda *args, **kwargs: None
    
    ray.init(local_mode=True)

    # 1. Register custom modules
    register_env("disaster_env", lambda config: DisasterEnv())
    ModelCatalog.register_custom_model("gnn_model", GNNPolicy)

    # 2. Build the exact configure requested 
    config = (
        PPOConfig()
        .environment("disaster_env")
        .framework("torch")
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .resources(num_gpus=1) # ← CHANGE THIS to 0 if CUDA fails to load
        .env_runners(num_env_runners=0) # 0 workers required for AirSim single-port socket safety
        .training(
            model={"custom_model": "gnn_model"},
            lr=3e-4,
            clip_param=0.2,
            train_batch_size=1000,
            minibatch_size=250,
            entropy_coeff=0.01  # Excite exploration for the UAVs
        )
        .callbacks(DisasterCallbacks)
        .multi_agent(
            # Shared Policy: All 4 drones map to the exact same 'default_policy' model
            policies={"shared_policy"},
            policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: "shared_policy",
        )
    )

    # 3. Initialize algorithm
    algo = config.build()
    
    print("====================================")
    print("🚀 GNN-PPO TRAINING STARTED")
    print("Press Ctrl+C cleanly to save checkpoint and exit.")
    print("====================================")

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Initialize the Academic Metrics Logger
    logger = MetricsLogger()

    try:
        # Full training loop: 1000 iterations
        for i in range(1, 1001):
            result = algo.train()
            
            reward = result["env_runners"]["episode_reward_mean"]
            coverage = result["custom_metrics"].get("coverage_mean", 0.0)
            rescues = result["custom_metrics"].get("rescues_mean", 0.0)
            
            print(f"Iter: {i:03d} | Reward: {reward:.2f} | Coverage: {coverage*100:.1f}%")
            
            # Phase 5: Log automatically to CSV
            logger.log_iteration(i, reward, coverage, rescues)
            
            # Render High-DPI graphs periodically to avoid bottlenecking the simulation
            if i % 10 == 0:  # Set to 10 for quick user feedback initially!
                logger.plot_metrics()
            
            # Save a perfectly uncorrupted backup checkpoint every 10 iterations securely!
            if i % 10 == 0:
                path = algo.save(checkpoint_dir=os.path.join(checkpoint_dir, f"checkpoint_{i}"))
                print(f"✅ Checkpoint saved at {path}")

    except KeyboardInterrupt:
        # Graceful handler requested
        print("\n⚠️ Training interrupted by user!")
        path = algo.save(checkpoint_dir=os.path.join(checkpoint_dir, "checkpoint_manual"))
        print(f"💾 Emergency Checkpoint saved at {path}")
    finally:
        algo.stop()
        ray.shutdown()
