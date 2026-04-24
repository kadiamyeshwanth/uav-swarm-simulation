#!/usr/bin/env python3
"""
PHASE2_QUICKSTART.py — One-Command Phase 2 Setup & Training

This script:
1. Verifies all Phase 2 components are working
2. Confirms environment and dependencies
3. Optionally starts training

Usage:
    python PHASE2_QUICKSTART.py              # Verify only
    python PHASE2_QUICKSTART.py --train     # Verify + train
    python PHASE2_QUICKSTART.py --train --steps 100000  # Custom steps

Features:
- Automatic dependency checking
- Colorized output
- Progress bar
- Graceful error handling
"""

import sys
import os
import argparse
import subprocess
from pathlib import Path
from datetime import datetime


class Colors:
    """ANSI color codes"""
    GREEN = '\033[92m'
    RED = '\033[91m'
    YELLOW = '\033[93m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    CYAN = '\033[96m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'


def print_banner():
    """Print Phase 2 banner"""
    banner = f"""
{Colors.CYAN}╔════════════════════════════════════════════════════════════════════╗
║                    UAV SWARM SIMULATION - PHASE 2                     ║
║              GNN Policy + RLlib Training Quick Start                  ║
╚════════════════════════════════════════════════════════════════════╝{Colors.ENDC}

{Colors.BOLD}🚀 Ready to train your multi-agent UAV swarm!{Colors.ENDC}

"""
    print(banner)


def check_dependencies():
    """Verify all required packages are installed"""
    print(f"{Colors.BOLD}[1/3] Checking dependencies...{Colors.ENDC}\n")
    
    required = {
        'torch': 'PyTorch',
        'gymnasium': 'Gymnasium',
        'ray': 'Ray',
        'numpy': 'NumPy',
        'yaml': 'PyYAML',
    }
    
    missing = []
    
    for module, name in required.items():
        try:
            __import__(module)
            print(f"  ✅ {name:20s} — installed")
        except ImportError:
            print(f"  ❌ {name:20s} — NOT FOUND")
            missing.append(name)
    
    if missing:
        print(f"\n{Colors.RED}❌ Missing packages:{Colors.ENDC}")
        for pkg in missing:
            print(f"     pip install {pkg}")
        return False
    
    print(f"\n{Colors.GREEN}✅ All dependencies installed{Colors.ENDC}\n")
    return True


def check_project_structure():
    """Verify project files exist"""
    print(f"{Colors.BOLD}[2/3] Checking project structure...{Colors.ENDC}\n")
    
    required_files = [
        'models/gnn_policy.py',
        'models/rllib_gnn.py',
        'envs/disaster_env.py',
        'training/train.py',
        'training/rllib_config.py',
        'verify_phase2.py',
    ]
    
    project_root = Path(__file__).parent
    missing = []
    
    for file_path in required_files:
        full_path = project_root / file_path
        if full_path.exists():
            print(f"  ✅ {file_path}")
        else:
            print(f"  ❌ {file_path}")
            missing.append(file_path)
    
    if missing:
        print(f"\n{Colors.RED}❌ Missing files:{Colors.ENDC}")
        for f in missing:
            print(f"     {f}")
        return False
    
    print(f"\n{Colors.GREEN}✅ Project structure intact{Colors.ENDC}\n")
    return True


def run_verification():
    """Run Phase 2 verification script"""
    print(f"{Colors.BOLD}[3/3] Running Phase 2 verification...{Colors.ENDC}\n")
    
    verify_script = Path(__file__).parent / 'verify_phase2.py'
    
    try:
        result = subprocess.run(
            [sys.executable, str(verify_script)],
            capture_output=False,
            timeout=60,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        print(f"{Colors.RED}❌ Verification timed out (>60s){Colors.ENDC}")
        return False
    except Exception as e:
        print(f"{Colors.RED}❌ Verification error: {e}{Colors.ENDC}")
        return False


def start_training(custom_steps: int = None):
    """Start RLlib training"""
    print(f"\n{Colors.BOLD}Starting training...{Colors.ENDC}\n")
    
    train_script = Path(__file__).parent / 'training' / 'train.py'
    
    # Build command
    cmd = [sys.executable, str(train_script)]
    
    if custom_steps:
        cmd.extend(['--steps', str(custom_steps)])
    
    print(f"{Colors.CYAN}Command:{Colors.ENDC}")
    print(f"  {' '.join(cmd)}\n")
    
    print(f"{Colors.YELLOW}ℹ️  Tips:{Colors.ENDC}")
    print(f"  • Press Ctrl+C to pause training (gracefully)")
    print(f"  • Checkpoints saved to: checkpoints/")
    print(f"  • Monitor metrics: tensorboard --logdir=logs")
    print(f"  • Resume: python training/train.py --checkpoint checkpoints/latest\n")
    
    try:
        result = subprocess.run(cmd)
        return result.returncode == 0
    except KeyboardInterrupt:
        print(f"\n{Colors.YELLOW}⚠️  Training paused by user{Colors.ENDC}")
        return True
    except Exception as e:
        print(f"{Colors.RED}❌ Training error: {e}{Colors.ENDC}")
        return False


def print_summary(checks_passed: bool, training_requested: bool, training_success: bool = None):
    """Print final summary"""
    print(f"\n{Colors.CYAN}╔════════════════════════════════════════════════════════════════════╗{Colors.ENDC}")
    print(f"{Colors.CYAN}║                          PHASE 2 SUMMARY                            ║{Colors.ENDC}")
    print(f"{Colors.CYAN}╚════════════════════════════════════════════════════════════════════╝{Colors.ENDC}\n")
    
    # Checks
    status = f"{Colors.GREEN}✅ PASSED{Colors.ENDC}" if checks_passed else f"{Colors.RED}❌ FAILED{Colors.ENDC}"
    print(f"Pre-flight checks:  {status}")
    
    if training_requested:
        if training_success is None:
            print(f"Training:           {Colors.YELLOW}IN PROGRESS...{Colors.ENDC}")
        else:
            status = f"{Colors.GREEN}✅ COMPLETE{Colors.ENDC}" if training_success else f"{Colors.RED}❌ FAILED{Colors.ENDC}"
            print(f"Training:           {status}")
    
    # Next steps
    print(f"\n{Colors.BOLD}📋 Next Steps:{Colors.ENDC}\n")
    
    if not checks_passed:
        print(f"  1. Fix the errors above")
        print(f"  2. Run this script again: python PHASE2_QUICKSTART.py")
    elif not training_requested:
        print(f"  1. Start training: python PHASE2_QUICKSTART.py --train")
        print(f"  2. Monitor: tensorboard --logdir=logs")
        print(f"  3. Wait for convergence (~10M steps, several hours)")
    else:
        print(f"  1. Monitor training in TensorBoard")
        print(f"  2. If interrupted, resume with: python training/train.py --checkpoint checkpoints/latest")
        print(f"  3. After training, evaluate: python scripts/eval_policy.py")
    
    print(f"\n{Colors.BOLD}📚 Documentation:{Colors.ENDC}\n")
    print(f"  • Full guide: PHASE2_README.md")
    print(f"  • Troubleshooting: PHASE2_DEBUG.md")
    print(f"  • API reference: {Colors.CYAN}https://docs.ray.io/en/latest/rllib/{Colors.ENDC}")
    
    print(f"\n" + "="*70 + "\n")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 2 Quick Start — GNN Policy Training",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python PHASE2_QUICKSTART.py              # Verify only
  python PHASE2_QUICKSTART.py --train     # Verify + train (10M steps default)
  python PHASE2_QUICKSTART.py --train --steps 500000  # Train 500k steps
        """,
    )
    parser.add_argument(
        '--train',
        action='store_true',
        help='Start training after verification',
    )
    parser.add_argument(
        '--steps',
        type=int,
        default=None,
        help='Training steps (default: 10M)',
    )
    parser.add_argument(
        '--skip-verify',
        action='store_true',
        help='Skip verification and start training directly',
    )
    
    args = parser.parse_args()
    
    print_banner()
    
    # Pre-flight checks
    if not args.skip_verify:
        deps_ok = check_dependencies()
        structure_ok = check_project_structure()
        verify_ok = run_verification()
        
        checks_passed = all([deps_ok, structure_ok, verify_ok])
    else:
        print(f"{Colors.YELLOW}⚠️  Skipping verification{Colors.ENDC}\n")
        checks_passed = True
    
    # Start training if requested
    training_success = None
    if checks_passed and (args.train or args.skip_verify):
        training_success = start_training(custom_steps=args.steps)
    
    # Summary
    print_summary(checks_passed, args.train or args.skip_verify, training_success)
    
    return 0 if checks_passed and (not (args.train or args.skip_verify) or training_success) else 1


if __name__ == "__main__":
    sys.exit(main())
