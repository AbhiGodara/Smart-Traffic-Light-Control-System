#!/usr/bin/env python3
# main.py — Entry point for Smart Traffic Light Control System
#
# Modes:
#   train    — Run Q-learning training loop
#   eval     — Compare trained agent vs baselines
#   viz      — Pygame live visualization (requires pygame)
#   plot     — Plot training metrics from CSV
#   demo     — Quick headless demo (10 episodes, no save)
#
# Examples:
#   python main.py train
#   python main.py train --resume
#   python main.py eval
#   python main.py viz --speed 2
#   python main.py plot
#   python main.py demo

import argparse


def main():
    parser = argparse.ArgumentParser(
        description="Smart Traffic Light Control — Q-Learning",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "mode",
        choices=["train", "eval", "viz", "plot", "demo"],
        help=(
            "train  → run training loop\n"
            "eval   → evaluate vs baselines\n"
            "viz    → live Pygame visualization\n"
            "plot   → plot training metrics\n"
            "demo   → quick headless demo"
        ),
    )
    parser.add_argument("--resume", action="store_true",
                        help="(train) resume from saved Q-table")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="(viz) speed multiplier for FPS")
    parser.add_argument("--episodes", type=int, default=None,
                        help="override number of eval / viz episodes")
    args = parser.parse_args()

    if args.mode == "train":
        from train import train
        train(resume=args.resume)

    elif args.mode == "eval":
        from evaluate import evaluate
        n = args.episodes or 30
        evaluate(num_episodes=n)

    elif args.mode == "viz":
        from agent       import QLearningAgent
        from visualizer  import TrafficVisualizer
        agent = QLearningAgent()
        agent.load()
        agent.epsilon = 0.0   # always greedy during viz
        viz = TrafficVisualizer(speed_multiplier=args.speed)
        n   = args.episodes or 5
        viz.run(agent, num_episodes=n)

    elif args.mode == "plot":
        from plot_results import plot
        plot()

    elif args.mode == "demo":
        _run_demo()


def _run_demo():
    """Quick sanity-check: train for 50 episodes, print summary, compare."""
    import config
    config.NUM_EPISODES  = 50
    config.EVAL_EVERY    = 25
    config.EPISODE_STEPS = 100

    print("\n  === DEMO MODE (50 episodes, 100 steps each) ===\n")
    from train    import train
    from evaluate import evaluate

    agent, rews, waits = train(resume=False, save_model=False)
    print("\n  Comparing to baselines ...")
    evaluate(num_episodes=10, agent=agent)


if __name__ == "__main__":
    main()