# plot_results.py — Plot training metrics from metrics.csv

import csv
import os
import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
except ImportError:
    print("matplotlib not installed — pip install matplotlib")
    raise

import config
from utils import moving_average


def load_metrics(path: str = config.METRICS_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(f"No metrics file found at '{path}'. Run train.py first.")

    train_rows, eval_rows = [], []
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = {k: float(v) if k not in ("mode",) else v for k, v in row.items()}
            d["episode"] = int(d["episode"])
            if row["mode"] == "train":
                train_rows.append(d)
            else:
                eval_rows.append(d)
    return train_rows, eval_rows


def plot(save_path: str = "training_results.png"):
    train_rows, eval_rows = load_metrics()

    episodes     = [r["episode"]        for r in train_rows]
    rewards      = [r["reward"]         for r in train_rows]
    waits        = [r["avg_wait"]       for r in train_rows]
    td_errors    = [r["mean_td_error"]  for r in train_rows]
    epsilons     = [r["epsilon"]        for r in train_rows]
    states_vis   = [r["states_visited"] for r in train_rows]

    mv_reward = moving_average(rewards, window=20)
    mv_wait   = moving_average(waits,   window=20)

    eval_eps  = [r["episode"]  for r in eval_rows]
    eval_rew  = [r["reward"]   for r in eval_rows]
    eval_wait = [r["avg_wait"] for r in eval_rows]

    fig = plt.figure(figsize=(14, 10), facecolor="#0e0e1a")
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.45, wspace=0.35)
    ax1 = fig.add_subplot(gs[0, :])   # full-width: reward
    ax2 = fig.add_subplot(gs[1, 0])
    ax3 = fig.add_subplot(gs[1, 1])
    ax4 = fig.add_subplot(gs[2, 0])
    ax5 = fig.add_subplot(gs[2, 1])

    axes = [ax1, ax2, ax3, ax4, ax5]
    for ax in axes:
        ax.set_facecolor("#141428")
        ax.tick_params(colors="#aab0c0", labelsize=9)
        ax.xaxis.label.set_color("#aab0c0")
        ax.yaxis.label.set_color("#aab0c0")
        for sp in ax.spines.values():
            sp.set_color("#2a2a4a")

    # 1. Reward over episodes
    ax1.plot(episodes, rewards, alpha=0.25, color="#3a7fd5", linewidth=0.6)
    mv_ep = episodes[len(episodes) - len(mv_reward):]
    ax1.plot(mv_ep, mv_reward, color="#5cb0ff", linewidth=1.8, label="Moving avg (20 ep)")
    if eval_eps:
        ax1.scatter(eval_eps, eval_rew, color="#f0c040", s=30, zorder=5,
                    label="Eval (greedy)")
    ax1.set_title("Total reward per episode", color="white", fontsize=12, pad=8)
    ax1.set_xlabel("Episode")
    ax1.set_ylabel("Reward")
    ax1.legend(facecolor="#1a1a35", labelcolor="white", fontsize=9)

    # 2. Average wait time
    ax2.plot(episodes, waits, alpha=0.25, color="#e06060", linewidth=0.6)
    mv_ep2 = episodes[len(episodes) - len(mv_wait):]
    ax2.plot(mv_ep2, mv_wait, color="#ff8080", linewidth=1.8)
    if eval_eps:
        ax2.scatter(eval_eps, eval_wait, color="#f0c040", s=25, zorder=5)
    ax2.set_title("Avg wait vehicles/step", color="white", fontsize=11, pad=8)
    ax2.set_xlabel("Episode")
    ax2.set_ylabel("Avg wait")

    # 3. TD error
    ax3.plot(episodes, td_errors, color="#60c080", linewidth=0.7, alpha=0.7)
    ax3.set_title("Mean TD error", color="white", fontsize=11, pad=8)
    ax3.set_xlabel("Episode")
    ax3.set_ylabel("|TD error|")

    # 4. Epsilon decay
    ax4.plot(episodes, epsilons, color="#c080f0", linewidth=1.5)
    ax4.set_title("Exploration rate (ε)", color="white", fontsize=11, pad=8)
    ax4.set_xlabel("Episode")
    ax4.set_ylabel("ε")
    ax4.set_ylim(0, 1)

    # 5. States visited
    ax5.plot(episodes, states_vis, color="#f0a040", linewidth=1.2)
    ax5.set_title("Q-table states discovered", color="white", fontsize=11, pad=8)
    ax5.set_xlabel("Episode")
    ax5.set_ylabel("# states")

    fig.suptitle("Smart Traffic Light — Q-Learning Training Results",
                 color="white", fontsize=14, y=0.98)

    plt.savefig(save_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"[Plot] Saved -> {save_path}")
    plt.show()


if __name__ == "__main__":
    plot()