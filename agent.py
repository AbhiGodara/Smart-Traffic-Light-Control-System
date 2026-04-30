# agent.py — Q-Learning Agent

import numpy as np
import pickle
import os
import config


class QLearningAgent:
    """
    Tabular Q-Learning agent for traffic signal control.

    Q(s, a) ← Q(s, a) + α * [r + γ * max_a'(Q(s', a')) − Q(s, a)]
    """

    def __init__(
        self,
        num_actions : int   = config.NUM_ACTIONS,
        alpha       : float = config.ALPHA,
        gamma       : float = config.GAMMA,
        epsilon     : float = config.EPSILON_START,
        epsilon_min : float = config.EPSILON_MIN,
        epsilon_decay: float= config.EPSILON_DECAY,
    ):
        self.num_actions   = num_actions
        self.alpha         = alpha
        self.gamma         = gamma
        self.epsilon       = epsilon
        self.epsilon_min   = epsilon_min
        self.epsilon_decay = epsilon_decay

        # Q-table stored as plain Python dict: state_tuple → [Q_a0, Q_a1]
        self.q_table: dict = {}

        # Tracking
        self.total_updates = 0

    # ── Policy ────────────────────────────────────────────────────────────────

    def select_action(self, state: tuple) -> int:
        """ε-greedy action selection."""
        if np.random.random() < self.epsilon:
            return np.random.randint(self.num_actions)          # explore
        return int(np.argmax(self._q_values(state)))            # exploit

    def select_greedy_action(self, state: tuple) -> int:
        """Pure greedy — used during evaluation."""
        return int(np.argmax(self._q_values(state)))

    # ── Learning ──────────────────────────────────────────────────────────────

    def update(self, state: tuple, action: int, reward: float, next_state: tuple):
        """Apply one Bellman update to the Q-table."""
        q_current  = self._q_values(state)[action]
        q_next_max = float(np.max(self._q_values(next_state)))

        td_target  = reward + self.gamma * q_next_max
        td_error   = td_target - q_current
        new_value  = q_current + self.alpha * td_error

        self.q_table.setdefault(state, [0.0] * self.num_actions)
        self.q_table[state][action] = new_value
        self.total_updates += 1

        return abs(td_error)   # return for logging

    def decay_epsilon(self):
        """Call once per episode after training."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    # ── Persistence ───────────────────────────────────────────────────────────

    def save(self, path: str = config.SAVE_PATH):
        data = {
            "q_table"    : self.q_table,
            "epsilon"    : self.epsilon,
            "total_updates": self.total_updates,
        }
        with open(path, "wb") as f:
            pickle.dump(data, f)
        print(f"[Agent] Q-table saved -> {path}  ({len(self.q_table)} states)")

    def load(self, path: str = config.SAVE_PATH):
        if not os.path.exists(path):
            print(f"[Agent] No checkpoint found at '{path}'. Starting fresh.")
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
        self.q_table      = data["q_table"]
        self.epsilon      = data.get("epsilon", self.epsilon_min)
        self.total_updates= data.get("total_updates", 0)
        print(f"[Agent] Loaded Q-table from '{path}'  ({len(self.q_table)} states)")

    # ── Diagnostics ───────────────────────────────────────────────────────────

    def get_stats(self) -> dict:
        if not self.q_table:
            return {"states_visited": 0, "mean_q": 0.0, "epsilon": self.epsilon}
        all_q = [v for vals in self.q_table.values() for v in vals]
        return {
            "states_visited": len(self.q_table),
            "mean_q"        : float(np.mean(all_q)),
            "max_q"         : float(np.max(all_q)),
            "epsilon"       : self.epsilon,
            "total_updates" : self.total_updates,
        }

    # ── Private ───────────────────────────────────────────────────────────────

    def _q_values(self, state: tuple) -> list:
        """Return Q-values for a state, initialising to zeros if unseen."""
        if state not in self.q_table:
            self.q_table[state] = [0.0] * self.num_actions
        return self.q_table[state]