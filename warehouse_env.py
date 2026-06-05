import numpy as np
import gymnasium as gym
from gymnasium import spaces

class WarehouseEnv(gym.Env):
    def __init__(self):
        super(WarehouseEnv, self).__init__()

        self.size = 8
        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=np.array([0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([1, 1, 1, 1, 1, 1, 1], dtype=np.float32),
            dtype=np.float32
        )

        self.robot_start = [0, 0]
        self.goal_pos    = [7, 7]

        self.obstacles = [
            [2,1],[2,2],[2,3],
            [5,4],[5,5]

        ]

        # ✅ 10 hand-picked safe positions — spread across the grid
        self.item_positions = [
            [0, 4],
            [1, 6],
            [3, 0],
            [3, 3],
            [4, 6],
            [6, 0],
            [6, 2],
            [6, 6],
            [1, 1],
            [4, 3],
        ]

        self.max_steps = 150
        self.item_pos  = self.item_positions[0].copy()
        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.robot_pos   = self.robot_start.copy()
        self.item_picked = False
        self.step_count  = 0
        # item_pos is set by visualize.py before reset — don't randomize here
        return self._get_obs(), {}

    def _get_obs(self):
        # Normalize everything to [0, 1] — helps neural network learn faster
        s = self.size - 1
        return np.array([
            self.robot_pos[0] / s,
            self.robot_pos[1] / s,
            self.goal_pos[0]  / s,
            self.goal_pos[1]  / s,
            self.item_pos[0]  / s if not self.item_picked else -1/s,
            self.item_pos[1]  / s if not self.item_picked else -1/s,
            float(self.item_picked)
        ], dtype=np.float32)

    def step(self, action):
        self.step_count += 1
        old_pos = self.robot_pos.copy()

        new_pos = self.robot_pos.copy()
        if action == 0: new_pos[0] = max(0, new_pos[0] - 1)
        elif action == 1: new_pos[0] = min(self.size-1, new_pos[0] + 1)
        elif action == 2: new_pos[1] = max(0, new_pos[1] - 1)
        elif action == 3: new_pos[1] = min(self.size-1, new_pos[1] + 1)

        terminated = False
        truncated  = False

        # Obstacle: stay in place, small penalty
        if new_pos in self.obstacles:
            reward = -10
        else:
            self.robot_pos = new_pos
            reward = -0.5  # tiny step penalty so agent isn't scared to move

        # Pick item
        if not self.item_picked and self.robot_pos == self.item_pos:
            self.item_picked = True
            reward = +50

        # Deliver to goal
        elif self.item_picked and self.robot_pos == self.goal_pos:
            reward = +200
            terminated = True

        # Distance shaping — always pulling toward the RIGHT target
        target   = self.item_pos if not self.item_picked else self.goal_pos
        old_dist = abs(old_pos[0]-target[0]) + abs(old_pos[1]-target[1])
        new_dist = abs(self.robot_pos[0]-target[0]) + abs(self.robot_pos[1]-target[1])
        reward  += (old_dist - new_dist) * 2.0  # +2 for getting closer, -2 for moving away

        if self.step_count >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {}
