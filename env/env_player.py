import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class PlayerEnv(gym.Env):
    def __init__(self, player_data, ball_data):
        super(PlayerEnv, self).__init__()

        self.player_data = player_data
        self.ball_data = ball_data
        self.max_steps = len(player_data) - 1
        self.step_count = 0

        self.observation_space = spaces.Box(
            low=-1000, high=1000, shape=(6,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(8)

        self.agent_pos = np.array([player_data.iloc[0]["x"], player_data.iloc[0]["y"]])

    def _get_obs(self):
        ball_pos = np.array([self.ball_data.iloc[self.step_count]["x"], 
                             self.ball_data.iloc[self.step_count]["y"]])
        target_pos = np.array([self.player_data.iloc[self.step_count]["x"], 
                               self.player_data.iloc[self.step_count]["y"]])
        return np.concatenate([self.agent_pos, ball_pos, target_pos]).astype(np.float32)

    def step(self, action):
        move_dict = {
            0: np.array([1, 0]),
            1: np.array([-1, 0]),
            2: np.array([0, 1]),
            3: np.array([0, -1]),
            4: np.array([1, 1]),
            5: np.array([1, -1]),
            6: np.array([-1, 1]),
            7: np.array([-1, -1])
        }
        self.agent_pos += move_dict[action] * 0.5

        target_pos = np.array([self.player_data.iloc[self.step_count]["x"], 
                               self.player_data.iloc[self.step_count]["y"]])

        dist = np.linalg.norm(self.agent_pos - target_pos)
        reward = -dist  

        self.step_count += 1
        done = self.step_count >= self.max_steps

        return self._get_obs(), reward, done, False, {}

    def reset(self, seed=None, options=None):
        self.step_count = 0
        self.agent_pos = np.array([self.player_data.iloc[0]["x"], self.player_data.iloc[0]["y"]])
        return self._get_obs(), {}
    
    def render(self):
        # İlk seferde figür oluştur
        if self.fig is None:
            self.fig, self.ax = plt.subplots()

        self.ax.clear()

        # Gerçek oyuncu
        self.ax.plot(self.player_data["x"], self.player_data["y"], 'g--', label="Gerçek Oyuncu")

        # Top
        self.ax.plot(self.ball_data["x"], self.ball_data["y"], 'ro', label="Top")

        # Ajan pozisyonu
        self.ax.plot(self.agent_pos[0], self.agent_pos[1], 'bo', label="Ajan")

        self.ax.legend()
        self.ax.set_xlim(-10, 110)  # sahaya göre ayarla
        self.ax.set_ylim(-10, 70)

        plt.pause(0.01)  # anlık güncelleme