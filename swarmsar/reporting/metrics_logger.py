import os

import matplotlib
matplotlib.use("Agg")  # headless: never open a window during training
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

class MetricsLogger:
    def __init__(self, output_dir=None):
        """
        Robust metric aggregator and data visualization suite geared for
        academic paper plotting.
        """
        if output_dir is None:
            from swarmsar import paths
            output_dir = str(paths.training_dir())
        self.output_dir = output_dir
        self.evidence_dir = os.path.join(output_dir, "evidence")
        self.csv_path = os.path.join(output_dir, "training_metrics.csv")
        
        # Ensure directories exist
        os.makedirs(self.evidence_dir, exist_ok=True)
        
        # Internal memory for tracking time-series data
        self.data = {
            "Iteration": [],
            "Reward": [],
            "Coverage": [],
            "Rescues": []
        }
        self.cumulative_rescues = 0.0
        
    def log_step(self, ep, reward, coverage, rescues):
        """Wrapper for log_iteration to support the new training loop."""
        self.log_iteration(ep, reward, coverage, rescues)

    def log_iteration(self, iter_num, reward, coverage_pct, recent_rescues):
        """Append a single iteration's metrics to memory and disk."""
        self.cumulative_rescues += recent_rescues
        
        self.data["Iteration"].append(iter_num)
        self.data["Reward"].append(reward)
        self.data["Coverage"].append(coverage_pct)
        self.data["Rescues"].append(self.cumulative_rescues)
        
        # Save exact snapshot safely to CSV
        df = pd.DataFrame(self.data)
        df.to_csv(self.csv_path, index=False)
        
    def plot_metrics(self):
        """Generate high-DPI paper-ready graphs using Seaborn aesthetics."""
        if len(self.data["Iteration"]) < 2:
            return  # Not enough data to map a trendline
            
        df = pd.DataFrame(self.data)
        
        # Use a clean, modern scientific theme
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_context("paper", font_scale=1.4)
        
        # Setup multi-axis grid
        fig, axs = plt.subplots(3, 1, figsize=(10, 14), sharex=True)
        
        # 1. Reward Curve
        sns.lineplot(data=df, x="Iteration", y="Reward", ax=axs[0], color="#1f77b4", linewidth=2.5)
        axs[0].set_ylabel("Mean Episode Reward")
        axs[0].set_title("GNN-PPO Swarm Learning Curve", fontweight='bold')
        
        # 2. Coverage
        sns.lineplot(data=df, x="Iteration", y="Coverage", ax=axs[1], color="#ff7f0e", linewidth=2.5)
        axs[1].set_ylabel("Map Coverage (%)")
        axs[1].set_title("Swarm Search Exploration Efficiency", fontweight='bold')
        
        # 3. Rescues
        sns.lineplot(data=df, x="Iteration", y="Rescues", ax=axs[2], color="#2ca02c", linewidth=2.5)
        axs[2].set_ylabel("Cumulative Rescues")
        axs[2].set_xlabel("Training Iterations")
        axs[2].set_title("Cumulative Audio-Visual Success Rate", fontweight='bold')
        
        plt.tight_layout(pad=3.0)
        
        # Save as high-DPI PNG for LaTeX or Word insertion
        output_file = os.path.join(self.evidence_dir, "training_performance.png")
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        plt.close(fig)
        
        print(f"📊 Paper-ready plots saved to: {output_file}")
