import numpy as np
import gymnasium as gym
from gymnasium import spaces

class WarehouseEnvLarge(gym.Env):

    def __init__(self):
        super(WarehouseEnvLarge, self).__init__()

        self.size = 10

        self.action_space = spaces.Discrete(4)

        self.observation_space = spaces.Box(
            low=np.array([0,0,0,0,-1,-1,0], dtype=np.float32),
            high=np.array([1,1,1,1,1,1,1], dtype=np.float32),
            dtype=np.float32
        )

        self.robot_start = [0,0]
        self.goal_pos = [9,9]

        # SIMPLE obstacle layout
        self.obstacles = [
            [2,2],[2,3],[2,4],
            [5,5],[5,6],[5,7],
            [7,2],[7,3]
        ]

        # ONLY 10 positions
        self.item_positions = [
            [0,5],
            [1,8],
            [3,0],
            [3,6],
            [4,9],
            [6,1],
            [6,8],
            [8,0],
            [8,5],
            [1,1]
        ]

        self.max_steps = 120

        self.item_pos = self.item_positions[0].copy()

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self.robot_pos = self.robot_start.copy()
        self.item_picked = False
        self.step_count = 0

        # RANDOM ITEM EACH EPISODE
        idx = np.random.randint(0, len(self.item_positions))
        self.item_pos = self.item_positions[idx].copy()

        return self._get_obs(), {}

    def _get_obs(self):

        s = self.size - 1

        return np.array([
            self.robot_pos[0] / s,
            self.robot_pos[1] / s,
            self.goal_pos[0] / s,
            self.goal_pos[1] / s,
            self.item_pos[0] / s if not self.item_picked else -1/s,
            self.item_pos[1] / s if not self.item_picked else -1/s,
            float(self.item_picked)
        ], dtype=np.float32)

    def step(self, action):

        self.step_count += 1

        old_pos = self.robot_pos.copy()

        new_pos = self.robot_pos.copy()

        if action == 0:
            new_pos[0] = max(0, new_pos[0] - 1)

        elif action == 1:
            new_pos[0] = min(self.size - 1, new_pos[0] + 1)

        elif action == 2:
            new_pos[1] = max(0, new_pos[1] - 1)

        elif action == 3:
            new_pos[1] = min(self.size - 1, new_pos[1] + 1)

        reward = -0.2
        terminated = False
        truncated = False

        # obstacle collision
        if new_pos in self.obstacles:
            reward = -15

        else:
            self.robot_pos = new_pos

        # PICK ITEM
        if not self.item_picked and self.robot_pos == self.item_pos:
            self.item_picked = True
            reward += 80

        # REACH GOAL
        elif self.item_picked and self.robot_pos == self.goal_pos:
            reward += 250
            terminated = True

        # DISTANCE SHAPING
        target = self.item_pos if not self.item_picked else self.goal_pos

        old_dist = abs(old_pos[0]-target[0]) + abs(old_pos[1]-target[1])
        new_dist = abs(self.robot_pos[0]-target[0]) + abs(self.robot_pos[1]-target[1])

        reward += (old_dist - new_dist) * 3

        if self.step_count >= self.max_steps:
            truncated = True

        return self._get_obs(), reward, terminated, truncated, {}