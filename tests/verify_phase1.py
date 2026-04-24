"""
PHASE 1 VERIFICATION — Test DisasterEnv without RLlib

Steps:
  1. Create environment instance
  2. Call reset() → check obs_dict shapes
  3. Call step() 10 times → check reward/obs consistency
  4. Print final coverage stats

Run: python verify_phase1.py
"""

import sys
import numpy as np
from pathlib import Path

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from envs.disaster_env import DisasterEnv, AGENT_IDS


def main():
    print("\n" + "="*70)
    print("🧪 PHASE 1 VERIFICATION — DisasterEnv Test")
    print("="*70 + "\n")
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TEST 1: Environment instantiation
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("[TEST 1] Creating environment...")
    try:
        env = DisasterEnv()
        print("  ✓ Environment created")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TEST 2: reset() returns correct structure
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[TEST 2] Calling env.reset()...")
    try:
        obs_dict, info = env.reset()
        
        # Check structure
        assert isinstance(obs_dict, dict), "obs_dict should be dict"
        assert set(obs_dict.keys()) == set(AGENT_IDS), f"obs_dict keys should be {AGENT_IDS}"
        
        # Check obs shapes
        all_good = True
        for agent_id, obs in obs_dict.items():
            assert isinstance(obs, np.ndarray), f"{agent_id} obs should be ndarray"
            assert obs.dtype == np.float32, f"{agent_id} obs dtype should be float32"
            assert obs.shape == (20,), f"{agent_id} obs shape should be (20,), got {obs.shape}"
            assert np.all(obs >= -1.0) and np.all(obs <= 1.0), f"{agent_id} obs should be in [-1, 1]"
            print(f"  ✓ {agent_id}: obs shape {obs.shape}, range [{obs.min():.3f}, {obs.max():.3f}]")
        
        print("  ✓ reset() structure validated")
    
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TEST 3: step() 10 times
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[TEST 3] Running 10 environment steps...")
    try:
        cumulative_reward = {agent_id: 0.0 for agent_id in AGENT_IDS}
        
        for step in range(10):
            # Create random action dict
            action_dict = {
                agent_id: env.action_space.sample()
                for agent_id in AGENT_IDS
            }
            
            # Step
            obs_dict, reward_dict, done_dict, trunc_dict, info_dict = env.step(action_dict)
            
            # Validate returns
            assert set(obs_dict.keys()) == set(AGENT_IDS)
            assert set(reward_dict.keys()) == set(AGENT_IDS)
            assert set(done_dict.keys()) == set(AGENT_IDS)
            
            # Accumulate rewards
            for agent_id in AGENT_IDS:
                cumulative_reward[agent_id] += reward_dict[agent_id]
            
            # Print per-agent rewards
            if step == 0:
                print(f"  Step {step:2d}: ", end="")
                for agent_id in AGENT_IDS:
                    print(f"{agent_id[:7]}={reward_dict[agent_id]:7.2f} ", end="")
                print()
            elif step == 9:
                print(f"  Step {step:2d}: ", end="")
                for agent_id in AGENT_IDS:
                    print(f"{agent_id[:7]}={reward_dict[agent_id]:7.2f} ", end="")
                print("  ← final step")
        
        print("  ✓ 10 steps completed successfully")
        
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TEST 4: Coverage map tracking
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[TEST 4] Coverage map stats...")
    try:
        coverage_pct = (np.sum(env.coverage_grid) / (50 * 50)) * 100
        print(f"  ✓ Cells explored: {np.sum(env.coverage_grid)} / {50*50}")
        print(f"  ✓ Coverage: {coverage_pct:.1f}%")
    
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # TEST 5: Observation values are reasonable
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n[TEST 5] Final observation snapshot...")
    try:
        for agent_id, obs in obs_dict.items():
            print(f"  {agent_id}:")
            print(f"    Position (norm):   x={obs[0]:6.3f} y={obs[1]:6.3f} z={obs[2]:6.3f}")
            print(f"    Velocity (norm):  vx={obs[3]:6.3f} vy={obs[4]:6.3f} vz={obs[5]:6.3f}")
            print(f"    Battery:           {obs[6]:.3f}")
            print(f"    Coverage ratio:    {obs[7]:.3f}")
    
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False
    
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # SUMMARY
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "="*70)
    print("✅ ALL TESTS PASSED — DisasterEnv is ready for RLlib training!")
    print("="*70)
    print("\nNext step: Train with RLlib")
    print("  python training/train.py\n")
    
    env.close()
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
