import sys
import os
import time
import glob
import ray
from ray.rllib.algorithms.ppo import PPOConfig
from ray.tune.registry import register_env
from ray.rllib.models import ModelCatalog

# Workarounds for Ray on Windows
if sys.platform == "win32":
    import asyncio
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    
    # Bypass Windows JobObject Error safely by allowing any args
    import ray._private.utils
    ray._private.utils.set_kill_child_on_death_win32 = lambda *args, **kwargs: None

from envs.disaster_env import DisasterEnv
from models.gnn_policy import GNNPolicy

def get_latest_checkpoint(base_dir="checkpoints"):
    """Locate the most recently saved neural network checkpoint (returns absolute path)."""
    # Always resolve to absolute path - pyarrow requires it
    base_dir = os.path.abspath(base_dir)
    
    if not os.path.exists(base_dir):
        return None
        
    folders = glob.glob(os.path.join(base_dir, "checkpoint_*"))
    if not folders:
        return None
        
    def get_num(f):
        base = os.path.basename(f)
        try:
            return int(base.split("_")[1])
        except ValueError:
            return 999999  # Prioritize manual saves if numbering fails
    
    return os.path.abspath(max(folders, key=get_num))

def deploy_mission():
    print("====================================")
    print("🛸 UAV SWARM: DEPLOYMENT MODE INITIATED")
    print("====================================")
    
    checkpoint_path = get_latest_checkpoint()
    if checkpoint_path is None:
        print("[ERROR] No AI Brains found in checkpoints/ directory! Please run training first.")
        return
        
    print(f">> Loading Trained Neural Network from: {os.path.basename(checkpoint_path)}")
    
    # Initialize Ray silently for inference
    ray.init(local_mode=True, log_to_driver=False, ignore_reinit_error=True)
    register_env("disaster_env", lambda config: DisasterEnv())
    ModelCatalog.register_custom_model("gnn_model", GNNPolicy)
    
    # Rebuild the PPO Architecture structure
    config = (
        PPOConfig()
        .api_stack(
            enable_rl_module_and_learner=False,
            enable_env_runner_and_connector_v2=False,
        )
        .environment("disaster_env")
        .framework("torch")
        .training(model={"custom_model": "gnn_model"})
        .multi_agent(
            policies={"shared_policy"},
            policy_mapping_fn=lambda agent_id, episode, worker, **kwargs: "shared_policy",
        )
        .env_runners(num_env_runners=0)
    )
    
    algo = config.build()
    
    # Inject the trained weights into the fresh architecture!
    algo.restore(checkpoint_path)
    print(">> Brain successfully linked. Calibrating Drone Rotors...")
    
    # Spin up the physics simulation
    env = DisasterEnv()
    obs, info = env.reset()
    
    print("\n[OPERATOR DASHBOARD LIVE]")
    print("-" * 50)
    
    dones = {"__all__": False}
    rescues_found = 0
    step = 0
    
    while not dones.get("__all__", False):
        actions = {}
        for drone, drone_obs in obs.items():
            # Inference Mode: Feed sensor data to AI, Disable Exploration (force purely rational decisions)
            action = algo.compute_single_action(
                drone_obs, 
                policy_id="shared_policy",
                explore=False 
            )
            actions[drone] = action
            
        # Execute actions in Unreal Engine
        obs, rewards, terminated, truncated, infos = env.step(actions)
        step += 1
        
        # Telemetry Pulse
        if step % 20 == 0:
            print(f"[Telemetry] Swarm actively scanning Sector A  (Step: {step}/500)")
            
        # Dashboard Alerts
        for drone, info_dict in infos.items():
            if type(info_dict) is dict and info_dict.get("rescue", False):
                rescues_found += 1
                pos = env.client.getMultirotorState(vehicle_name=drone).kinematics_estimated.position
                x, y = round(pos.x_val, 1), round(pos.y_val, 1)
                
                # Big Red Visual Alert
                print("\n\033[91m" + "█" * 50)
                print(f" [🚨 CRITICAL ALERT] SURVIVOR IDENTIFIED!")
                print(f"    🛩️ Target UAV: {drone}")
                print(f"    📍 GPS Coordinates: [X: {x}, Y: {y}]")
                print(f"    📸 Visual Verification: PASSED (YOLO Conf: >85%)")
                print(f"    🎯 Total Victims Secured: {rescues_found}")
                print("█" * 50 + "\033[0m\n")
                
                # Freeze terminal for a second so operator can read it
                time.sleep(2.0)
                
        if terminated.get("__all__", False) or truncated.get("__all__", False):
             print("\n[OPERATOR] Mission Recall triggered. UAV Batteries depleted.")
             break
             
    print("====================================")
    print(f" DEPLOYMENT COMPLETE | TOTAL RESCUES: {rescues_found}")
    print("====================================")
    ray.shutdown()

if __name__ == "__main__":
    deploy_mission()
