# evaluate.py — Evaluate trained agent vs. fixed-time baseline

import numpy as np
import config
from environment import TrafficEnvironment
from agent       import QLearningAgent


# ── Baselines ─────────────────────────────────────────────────────────────────

def fixed_time_policy(step: int, cycle: int = 20) -> int:
    """Switch phase every `cycle` steps — classic fixed-time control."""
    return (step // cycle) % config.NUM_ACTIONS


def random_policy() -> int:
    """Completely random phase selection."""
    return np.random.randint(config.NUM_ACTIONS)


# ── Evaluation helpers ────────────────────────────────────────────────────────

def run_policy(policy_fn, num_episodes: int = 20) -> dict:
    """
    Run a callable policy for N episodes.
    policy_fn(step, queues, phase) → action int
    """
    env = TrafficEnvironment()
    all_rewards, all_waits = [], []

    for _ in range(num_episodes):
        state = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action = policy_fn(env.step_count, env.get_queue_lengths(), env.get_phase())
            state, reward, done, info = env.step(action)
            ep_reward += reward
        all_rewards.append(ep_reward)
        all_waits.append(info["total_wait"] / config.EPISODE_STEPS)

    return {
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward" : float(np.std(all_rewards)),
        "mean_wait"  : float(np.mean(all_waits)),
        "std_wait"   : float(np.std(all_waits)),
    }


def run_ql_agent(agent: QLearningAgent, num_episodes: int = 20) -> dict:
    """Run trained Q-learning agent greedily."""
    env = TrafficEnvironment()
    all_rewards, all_waits = [], []

    for _ in range(num_episodes):
        state = env.reset()
        ep_reward, done = 0.0, False
        while not done:
            action = agent.select_greedy_action(state)
            state, reward, done, info = env.step(action)
            ep_reward += reward
        all_rewards.append(ep_reward)
        all_waits.append(info["total_wait"] / config.EPISODE_STEPS)

    return {
        "mean_reward": float(np.mean(all_rewards)),
        "std_reward" : float(np.std(all_rewards)),
        "mean_wait"  : float(np.mean(all_waits)),
        "std_wait"   : float(np.std(all_waits)),
    }


# ── Pretty printer ────────────────────────────────────────────────────────────

def print_comparison(results: dict):
    print("\n" + "=" * 62)
    print(f"  {'Policy':<20} {'Avg Reward':>12} {'±':>4} {'Avg Wait/step':>14} {'±':>4}")
    print("  " + "-" * 58)
    for name, r in results.items():
        print(f"  {name:<20} {r['mean_reward']:>12.1f} {r['std_reward']:>4.1f} "
              f"{r['mean_wait']:>14.3f} {r['std_wait']:>4.3f}")
    print("=" * 62)

    # Improvement over fixed-time
    if "Fixed-time (20s)" in results and "Q-Learning" in results:
        base  = results["Fixed-time (20s)"]["mean_wait"]
        ql    = results["Q-Learning"]["mean_wait"]
        delta = (base - ql) / abs(base) * 100
        sign  = "better" if delta > 0 else "worse"
        print(f"\n  Q-Learning is {abs(delta):.1f}% {sign} than fixed-time control.")


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate(num_episodes: int = 30, agent: QLearningAgent = None):
    if agent is None:
        agent = QLearningAgent()
        agent.load(config.SAVE_PATH)
    agent.epsilon = 0.0   # fully greedy

    print(f"\nEvaluating over {num_episodes} episodes each ...")

    results = {
        "Random"           : run_policy(lambda s, q, p: random_policy(),         num_episodes),
        "Fixed-time (20s)" : run_policy(lambda s, q, p: fixed_time_policy(s, 20),num_episodes),
        "Fixed-time (10s)" : run_policy(lambda s, q, p: fixed_time_policy(s, 10),num_episodes),
        "Q-Learning"       : run_ql_agent(agent, num_episodes),
    }

    print_comparison(results)
    return results


if __name__ == "__main__":
    evaluate()