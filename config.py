# config.py — Centralized configuration for Smart Traffic Light Control System

# ── Environment ──────────────────────────────────────────────────────────────
NUM_LANES        = 4          # N, S, E, W
MAX_QUEUE        = 10         # max vehicles per lane (state clipped here)
ARRIVAL_RATE     = 0.3        # avg vehicles arriving per lane per step (Poisson λ)
MIN_GREEN_STEPS  = 5          # minimum steps a phase must stay green
EPISODE_STEPS    = 300        # time-steps per training episode

# ── Q-Learning ────────────────────────────────────────────────────────────────
ALPHA            = 0.1        # learning rate
GAMMA            = 0.95       # discount factor
EPSILON_START    = 1.0        # initial exploration rate
EPSILON_MIN      = 0.05       # minimum exploration rate
EPSILON_DECAY    = 0.995      # multiplicative decay per episode

# ── Training ─────────────────────────────────────────────────────────────────
NUM_EPISODES     = 500        # total training episodes
EVAL_EVERY       = 50         # run evaluation episode every N episodes
SAVE_PATH        = "q_table.pkl"
METRICS_PATH     = "metrics.csv"

# ── Phases (which lanes get green) ───────────────────────────────────────────
# 0 → N-S green, E-W red   |   1 → E-W green, N-S red
PHASES = {
    0: [0, 2],   # lanes: North=0, South=2 get green
    1: [1, 3],   # lanes: East=1,  West=3  get green
}
NUM_ACTIONS = len(PHASES)   # 2

# ── Visualization ─────────────────────────────────────────────────────────────
WINDOW_WIDTH     = 600
WINDOW_HEIGHT    = 600
FPS              = 10
CELL_SIZE        = 20        # pixels per vehicle cell in lane display