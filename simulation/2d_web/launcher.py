"""
2D Swarm Simulation Launcher
Easy interface to run GNN+PPO 2D visualization
"""

import subprocess
import sys
import os

def print_banner():
    print("\n" + "="*70)
    print("  2D SWARM SIMULATION - GNN+PPO VISUALIZATION".center(70))
    print("="*70 + "\n")

def print_menu():
    print("What would you like to do?\n")
    print("  1. Train new model (50 episodes, with GUI)")
    print("  2. Quick test (10 episodes, fast)")
    print("  3. Watch trained model (inference)")
    print("  4. Advanced options")
    print("  5. Exit\n")

def get_checkpoint_list():
    """List available checkpoints"""
    checkpoints = []
    if os.path.exists('checkpoints'):
        for f in sorted(os.listdir('checkpoints')):
            if 'gnn_2d' in f and f.endswith('.pth'):
                checkpoints.append(f)
    return checkpoints

def run_training(episodes, device='cuda'):
    """Run training"""
    print(f"\n[LAUNCHING] Training with {episodes} episodes...")
    print(f"[DEVICE] {device}")
    print("Press ESC to stop training anytime\n")
    # Change back to project root for execution
    os.chdir('..')
    os.system(f"python simulation/train_2d_gnn_ppo.py --episodes {episodes} --device {device}")

def run_inference(checkpoint, episodes=5):
    """Run inference with checkpoint"""
    if not os.path.exists(checkpoint):
        print(f"[ERROR] Checkpoint not found: {checkpoint}")
        return
    
    print(f"\n[LOADING] {checkpoint}")
    print(f"[RUNNING] {episodes} episodes with trained model...\n")
    os.system(f"python simulation/train_2d_gnn_ppo.py --episodes {episodes} --load {checkpoint}")

def main():
    """Main interactive launcher"""
    
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    
    while True:
        print_banner()
        print_menu()
        
        choice = input("Enter choice (1-5): ").strip()
        
        if choice == '1':
            # Train
            print("\n[CONFIG] Training options:")
            print("  Episodes: default=50")
            episodes = input("Enter episodes (or press Enter for 50): ").strip()
            episodes = int(episodes) if episodes else 50
            
            device = input("GPU/CPU? (c for CUDA, u for CPU, Enter for auto): ").strip().lower()
            if device == 'c':
                device = 'cuda'
            elif device == 'u':
                device = 'cpu'
            else:
                device = 'cuda' if __import__('torch').cuda.is_available() else 'cpu'
            
            run_training(episodes, device)
        
        elif choice == '2':
            # Quick test
            print("\n[LAUNCHING] Quick 10-episode test...")
            run_training(10, 'cuda')
        
        elif choice == '3':
            # Inference
            print("\nAvailable checkpoints:")
            checkpoints = get_checkpoint_list()
            
            if not checkpoints:
                print("  [NO CHECKPOINTS FOUND]")
                print("  Train a model first (option 1 or 2)")
            else:
                for i, cp in enumerate(checkpoints, 1):
                    print(f"  {i}. {cp}")
                
                idx = input("\nSelect checkpoint (number): ").strip()
                try:
                    idx = int(idx) - 1
                    if 0 <= idx < len(checkpoints):
                        checkpoint = f"checkpoints/{checkpoints[idx]}"
                        run_inference(checkpoint, episodes=5)
                    else:
                        print("[ERROR] Invalid selection")
                except ValueError:
                    print("[ERROR] Invalid input")
        
        elif choice == '4':
            # Advanced
            print("\n[ADVANCED OPTIONS]")
            print("Manual command format:")
            print("  python simulation/train_2d_gnn_ppo.py --episodes N --device DEVICE [--load CHECKPOINT]\n")
            print("Examples:")
            print("  python simulation/train_2d_gnn_ppo.py --episodes 100 --device cuda")
            print("  python simulation/train_2d_gnn_ppo.py --episodes 5 --load checkpoints/gnn_2d_ep_50.pth\n")
            
            cmd = input("Enter custom command (or press Enter to skip): ").strip()
            if cmd:
                os.system(cmd)
        
        elif choice == '5':
            print("\n[EXIT] Goodbye!")
            break
        
        else:
            print("[ERROR] Invalid choice. Try again.\n")
            input("Press Enter to continue...")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n[INTERRUPTED] Training stopped.")
        sys.exit(0)
