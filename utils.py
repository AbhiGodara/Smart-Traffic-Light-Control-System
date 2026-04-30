# utils.py — Utility functions

import numpy as np


def moving_average(data: list, window: int = 20) -> np.ndarray:
    """Compute a centred moving average of a list."""
    if len(data) < window:
        return np.array(data)
    return np.convolve(data, np.ones(window) / window, mode="valid")


def print_progress(episode, total, avg_reward, avg_wait, epsilon,
                   states_visited, elapsed_sec):
    """Print a one-line training progress summary."""
    pct   = episode / total * 100
    bar_w = 20
    filled = int(bar_w * episode / total)
    bar   = "#" * filled + "-" * (bar_w - filled)
    print(
        f"  [{bar}] {pct:5.1f}%  ep={episode:>4}  "
        f"rew={avg_reward:>8.1f}  wait={avg_wait:.3f}  "
        f"eps={epsilon:.3f}  states={states_visited:>4}  "
        f"t={elapsed_sec:.0f}s"
    )

