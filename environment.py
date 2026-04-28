# environment.py — Traffic Intersection Environment

import numpy as np
import config


class TrafficEnvironment:
    """
    Simulates a 4-way intersection with 2 signal phases.

    State : tuple of (q0, q1, q2, q3, current_phase, steps_on_phase)
            qi is the clamped queue length [0, MAX_QUEUE] for each lane.
    Action: 0 → keep / switch to N-S green
            1 → keep / switch to E-W green
    Reward: negative total waiting time (more vehicles waiting → more penalty)
    """

    def __init__(self, arrival_rate: float = config.ARRIVAL_RATE):
        self.arrival_rate   = arrival_rate
        self.num_lanes      = config.NUM_LANES
        self.max_queue      = config.MAX_QUEUE
        self.min_green      = config.MIN_GREEN_STEPS
        self.phases         = config.PHASES
        self.num_actions    = config.NUM_ACTIONS

        self.queues         = np.zeros(self.num_lanes, dtype=int)
        self.current_phase  = 0
        self.steps_on_phase = 0
        self.total_wait     = 0   # cumulative waiting across episode
        self.step_count     = 0

    # ── Core API ──────────────────────────────────────────────────────────────

    def reset(self) -> tuple:
        """Reset env to initial state and return the first observation."""
        self.queues         = np.zeros(self.num_lanes, dtype=int)
        self.current_phase  = 0
        self.steps_on_phase = 0
        self.total_wait     = 0
        self.step_count     = 0
        return self._get_state()

    def step(self, action: int):
        """
        Apply action, simulate one time-step, return (next_state, reward, done, info).
        """
        assert action in range(self.num_actions), f"Invalid action {action}"

        # Phase switching is only allowed if min_green has been served
        if action != self.current_phase:
            if self.steps_on_phase >= self.min_green:
                self.current_phase  = action
                self.steps_on_phase = 0

        # 1. Vehicles depart on green lanes (up to 2 per step)
        for lane in self.phases[self.current_phase]:
            departures = min(self.queues[lane], 2)
            self.queues[lane] -= departures

        # 2. Vehicles arrive on all lanes (Poisson random)
        arrivals = np.random.poisson(self.arrival_rate, size=self.num_lanes)
        self.queues = np.clip(self.queues + arrivals, 0, self.max_queue)

        # 3. Compute reward: negative sum of all waiting vehicles
        total_waiting  = int(self.queues.sum())
        reward         = -total_waiting
        self.total_wait += total_waiting

        # 4. Advance counters
        self.steps_on_phase += 1
        self.step_count      += 1
        done = self.step_count >= config.EPISODE_STEPS

        info = {
            "queues"       : self.queues.copy(),
            "phase"        : self.current_phase,
            "total_wait"   : self.total_wait,
            "step"         : self.step_count,
        }
        return self._get_state(), reward, done, info

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _get_state(self) -> tuple:
        """
        Encode environment state as a hashable tuple for the Q-table.
        Buckets queue lengths into 3 bins to keep the state space manageable.
        """
        bucketed = tuple(self._bucket(q) for q in self.queues)
        steps_bin = min(self.steps_on_phase // self.min_green, 3)  # 0-3
        return bucketed + (self.current_phase, steps_bin)

    @staticmethod
    def _bucket(q: int) -> int:
        """Map raw queue length to a coarse bin: 0, 1, or 2."""
        if q == 0:
            return 0
        elif q <= 4:
            return 1
        else:
            return 2

    def get_queue_lengths(self) -> np.ndarray:
        return self.queues.copy()

    def get_phase(self) -> int:
        return self.current_phase

    def action_space_n(self) -> int:
        return self.num_actions

    def state_space_size(self) -> dict:
        """Return a description of how many unique states exist."""
        bins_per_lane  = 3       # 0, 1, 2
        phase_bins     = 2       # 0 or 1
        step_bins      = 4       # 0-3
        total = (bins_per_lane ** self.num_lanes) * phase_bins * step_bins
        return {"total_states": total, "bins_per_lane": bins_per_lane}