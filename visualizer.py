# visualizer.py — Live Pygame Visualization of the Traffic Intersection

"""
Draws a top-down 4-way intersection with:
  • Animated vehicle queues for each lane
  • Traffic light circles (red / green)
  • Episode / step / reward HUD
  • Runs at a controllable FPS so you can watch the agent in action

Run via:  python main.py --mode viz
"""

import sys
import time
import numpy as np

try:
    import pygame
except ImportError:
    pygame = None

import config
from environment import TrafficEnvironment
from agent       import QLearningAgent


# ── Colours ───────────────────────────────────────────────────────────────────
BLACK      = (  0,   0,   0)
WHITE      = (255, 255, 255)
DARK_GRAY  = ( 40,  40,  40)
ROAD_GRAY  = ( 80,  80,  80)
LINE_GRAY  = (120, 120, 120)
GREEN_DARK = ( 30, 160,  60)
RED_DARK   = (180,  30,  30)
AMBER_COL  = (220, 160,  30)
BLUE_CAR   = ( 60, 140, 220)
HUD_BG     = ( 15,  15,  30)
HUD_TEXT   = (200, 210, 230)

LANE_NAMES = ["North", "East", "South", "West"]
LANE_DIRS  = {0: "↓", 1: "←", 2: "↑", 3: "→"}   # direction toward intersection


class TrafficVisualizer:
    def __init__(self, speed_multiplier: float = 1.0):
        if pygame is None:
            raise RuntimeError("pygame not installed — run:  pip install pygame")
        pygame.init()
        self.W = config.WINDOW_WIDTH
        self.H = config.WINDOW_HEIGHT
        self.screen  = pygame.display.set_mode((self.W, self.H + 120))
        pygame.display.set_caption("Smart Traffic Light — Q-Learning")
        self.clock   = pygame.time.Clock()
        self.fps     = max(1, int(config.FPS * speed_multiplier))
        self.font_sm = pygame.font.SysFont("monospace", 13)
        self.font_md = pygame.font.SysFont("monospace", 16, bold=True)
        self.font_lg = pygame.font.SysFont("monospace", 22, bold=True)

        # Intersection geometry (centre of canvas)
        self.cx = self.W // 2
        self.cy = self.H // 2
        self.road_w    = 60    # road width px
        self.car_size  = 12    # vehicle square px
        self.car_gap   = 16    # spacing between cars

    # ── Public API ────────────────────────────────────────────────────────────

    def run(self, agent: QLearningAgent, num_episodes: int = 5):
        env = TrafficEnvironment()
        for ep in range(1, num_episodes + 1):
            state     = env.reset()
            ep_reward = 0.0
            done      = False
            while not done:
                # Handle quit
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        pygame.quit(); sys.exit()
                    if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                        pygame.quit(); sys.exit()

                action = agent.select_greedy_action(state)
                state, reward, done, info = env.step(action)
                ep_reward += reward

                self._draw(info, ep, ep_reward, agent.epsilon)
                self.clock.tick(self.fps)

        pygame.quit()

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _draw(self, info: dict, episode: int, ep_reward: float, epsilon: float):
        self.screen.fill(DARK_GRAY)
        self._draw_roads()
        self._draw_vehicles(info["queues"])
        self._draw_signals(info["phase"])
        self._draw_hud(info, episode, ep_reward, epsilon)
        pygame.display.flip()

    def _draw_roads(self):
        cx, cy, rw = self.cx, self.cy, self.road_w
        # Vertical road (N-S)
        pygame.draw.rect(self.screen, ROAD_GRAY,
                         (cx - rw//2, 0, rw, self.H))
        # Horizontal road (E-W)
        pygame.draw.rect(self.screen, ROAD_GRAY,
                         (0, cy - rw//2, self.W, rw))
        # Intersection box
        pygame.draw.rect(self.screen, LINE_GRAY,
                         (cx - rw//2, cy - rw//2, rw, rw))
        # Centre lines (dashed) — vertical
        for y in range(0, self.H, 20):
            pygame.draw.line(self.screen, LINE_GRAY,
                             (cx, y), (cx, min(y+10, self.H)), 1)
        # Centre lines — horizontal
        for x in range(0, self.W, 20):
            pygame.draw.line(self.screen, LINE_GRAY,
                             (x, cy), (min(x+10, self.W), cy), 1)

    def _draw_vehicles(self, queues: np.ndarray):
        cx, cy, rw = self.cx, self.cy, self.road_w
        cs, cg = self.car_size, self.car_gap

        # Lane 0 — North (cars approaching from top, stacking up above centre)
        for i in range(queues[0]):
            x = cx - rw//4 - cs//2
            y = cy - rw//2 - cs - i * cg
            if y > 0:
                pygame.draw.rect(self.screen, BLUE_CAR, (x, y, cs, cs), border_radius=2)

        # Lane 1 — East (cars approaching from right, stacking right of centre)
        for i in range(queues[1]):
            x = cx + rw//2 + i * cg
            y = cy - rw//4 - cs//2
            if x < self.W:
                pygame.draw.rect(self.screen, BLUE_CAR, (x, y, cs, cs), border_radius=2)

        # Lane 2 — South (cars approaching from bottom, stacking below centre)
        for i in range(queues[2]):
            x = cx + rw//4 - cs//2
            y = cy + rw//2 + i * cg
            if y < self.H:
                pygame.draw.rect(self.screen, BLUE_CAR, (x, y, cs, cs), border_radius=2)

        # Lane 3 — West (cars approaching from left, stacking left of centre)
        for i in range(queues[3]):
            x = cx - rw//2 - cs - i * cg
            y = cy + rw//4 - cs//2
            if x > 0:
                pygame.draw.rect(self.screen, BLUE_CAR, (x, y, cs, cs), border_radius=2)

    def _draw_signals(self, phase: int):
        """Draw traffic light indicators near the intersection."""
        cx, cy, rw = self.cx, self.cy, self.road_w
        r = 10   # light radius

        # N-S lights (lanes 0 & 2)
        ns_col = GREEN_DARK if phase == 0 else RED_DARK
        pygame.draw.circle(self.screen, ns_col, (cx - rw//2 - 18, cy - rw//2 - 18), r)
        pygame.draw.circle(self.screen, ns_col, (cx + rw//2 + 18, cy + rw//2 + 18), r)

        # E-W lights (lanes 1 & 3)
        ew_col = GREEN_DARK if phase == 1 else RED_DARK
        pygame.draw.circle(self.screen, ew_col, (cx + rw//2 + 18, cy - rw//2 - 18), r)
        pygame.draw.circle(self.screen, ew_col, (cx - rw//2 - 18, cy + rw//2 + 18), r)

        # Labels
        ns_lbl = self.font_sm.render("N-S", True, WHITE)
        ew_lbl = self.font_sm.render("E-W", True, WHITE)
        self.screen.blit(ns_lbl, (cx - 35, 10))
        self.screen.blit(ew_lbl, (self.W - 50, 10))

    def _draw_hud(self, info: dict, episode: int, ep_reward: float, epsilon: float):
        hud_y = self.H
        pygame.draw.rect(self.screen, HUD_BG, (0, hud_y, self.W, 120))

        q = info["queues"]
        lines = [
            f"Episode {episode:>3}   Step {info['step']:>3}/{config.EPISODE_STEPS}   "
            f"Reward {ep_reward:>8.1f}   ε={epsilon:.3f}",
            f"Queues:  N={q[0]:>2}  E={q[1]:>2}  S={q[2]:>2}  W={q[3]:>2}   "
            f"Phase={'N-S' if info['phase']==0 else 'E-W'} GREEN",
            f"Total wait so far: {info['total_wait']:>5}  "
            f"Avg wait/step: {info['total_wait']/max(info['step'],1):.2f}",
        ]
        for i, line in enumerate(lines):
            surf = self.font_sm.render(line, True, HUD_TEXT)
            self.screen.blit(surf, (10, hud_y + 10 + i * 22))

        # Phase indicator bar
        phase_col = GREEN_DARK if info["phase"] == 0 else AMBER_COL
        phase_txt = ("● N-S GREEN  ○ E-W RED"
                     if info["phase"] == 0 else
                     "○ N-S RED   ● E-W GREEN")
        bar_surf = self.font_md.render(phase_txt, True, phase_col)
        self.screen.blit(bar_surf, (10, hud_y + 76))