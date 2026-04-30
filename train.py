# train.py — Training loop for Q-Learning Traffic Agent

import csv
import time
import numpy as np

import config
from environment import TrafficEnvironment
from agent       import QLearningAgent
from utils       import print_progress, moving_average


def run_episode(env: TrafficEnvironment, agent: QLearningAgent, train: bool = True):
    """
    Run one full episode.
    If train=True  → use ε-greedy + Q-updates.
    If train=False → use greedy policy, no updates (evaluation mode).
    """
    state   = env.reset()
    ep_reward   = 0.0
    ep_td_error = 0.0
    ep_steps    = 0

    while True:
        if train:
            action = agent.select_action(state)
        else:
            action = agent.select_greedy_action(state)

        next_state, reward, done, info = env.step(action)
        ep_reward += reward

        if train:
            td_err      = agent.update(state, action, reward, next_state)
            ep_td_error += td_err

        state     = next_state
        ep_steps += 1

        if done:
            break

    avg_wait = info["total_wait"] / max(ep_steps, 1)
    return {
        "total_reward" : ep_reward,
        "avg_wait"     : avg_wait,
        "mean_td_error": ep_td_error / max(ep_steps, 1),
        "steps"        : ep_steps,
        "final_queues" : info["queues"].tolist(),
    }


def train(resume: bool = False, save_model: bool = True):
    """Full training loop with periodic evaluation and CSV logging."""
    env   = TrafficEnvironment()
    agent = QLearningAgent()

    if resume:
        agent.load(config.SAVE_PATH)

    # ── CSV metrics file ─────────────────────────────────────────────────────
    csv_file = open(config.METRICS_PATH, "w", newline="")
    writer   = csv.DictWriter(csv_file, fieldnames=[
        "episode", "reward", "avg_wait", "mean_td_error",
        "epsilon", "states_visited", "mode"
    ])
    writer.writeheader()

    print("=" * 60)
    print("  Smart Traffic Light — Q-Learning Training")
    print(f"  Episodes : {config.NUM_EPISODES}")
    print(f"  alpha={config.ALPHA}  gamma={config.GAMMA}  eps-decay={config.EPSILON_DECAY}")
    state_info = env.state_space_size()
    print(f"  State space: ~{state_info['total_states']} states")
    print("=" * 60)

    reward_history = []
    wait_history   = []
    t_start        = time.time()

    for ep in range(1, config.NUM_EPISODES + 1):

        # Training episode
        result = run_episode(env, agent, train=True)
        agent.decay_epsilon()
        reward_history.append(result["total_reward"])
        wait_history.append(result["avg_wait"])
        stats = agent.get_stats()

        writer.writerow({
            "episode"       : ep,
            "reward"        : round(result["total_reward"], 2),
            "avg_wait"      : round(result["avg_wait"], 3),
            "mean_td_error" : round(result["mean_td_error"], 4),
            "epsilon"       : round(stats["epsilon"], 4),
            "states_visited": stats["states_visited"],
            "mode"          : "train",
        })

        # Periodic evaluation
        if ep % config.EVAL_EVERY == 0:
            eval_result = run_episode(env, agent, train=False)
            writer.writerow({
                "episode"       : ep,
                "reward"        : round(eval_result["total_reward"], 2),
                "avg_wait"      : round(eval_result["avg_wait"], 3),
                "mean_td_error" : 0.0,
                "epsilon"       : 0.0,
                "states_visited": stats["states_visited"],
                "mode"          : "eval",
            })
            csv_file.flush()

            elapsed = time.time() - t_start
            mv_rew  = np.mean(reward_history[-config.EVAL_EVERY:])
            mv_wait = np.mean(wait_history[-config.EVAL_EVERY:])
            print_progress(ep, config.NUM_EPISODES, mv_rew, mv_wait,
                           stats["epsilon"], stats["states_visited"], elapsed)

        # Save checkpoint every 100 episodes
        if save_model and ep % 100 == 0:
            agent.save(config.SAVE_PATH)

    # Final save
    if save_model:
        agent.save(config.SAVE_PATH)
    csv_file.close()

    elapsed = time.time() - t_start
    print("\n" + "=" * 60)
    print(f"  Training complete in {elapsed:.1f}s")
    print(f"  Final avg reward (last 50 ep): {np.mean(reward_history[-50:]):.1f}")
    print(f"  Final avg wait   (last 50 ep): {np.mean(wait_history[-50:]):.3f}")
    print(f"  Q-table states: {len(agent.q_table)}")
    print("=" * 60)

    return agent, reward_history, wait_history


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true", help="Resume from saved Q-table")
    args = parser.parse_args()
    train(resume=args.resume)