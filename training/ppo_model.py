import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import os
from datetime import datetime

class SoccerImitationEnv(gym.Env):
    def __init__(self, real_data, ball_data, opp_data):
        super(SoccerImitationEnv, self).__init__()
        
        self.real_data = real_data  # Taklit edilecek gerçek oyuncu
        self.ball_data = ball_data  # Top verisi
        self.opp_data = opp_data    # Rakip oyuncular listesi (2 tane olmalı)
        self.current_frame = 0
        
        # Observation: [agent_x, agent_y, ball_x, ball_y, opp1_x, opp1_y, opp2_x, opp2_y]
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(8,), dtype=np.float32
        )
        
        # Actions: 8 yön + durma
        self.action_space = spaces.Discrete(9)
        
        # Başlangıç pozisyonu
        self.agent_pos = np.array([
            self.real_data.iloc[0]["position_x"],
            self.real_data.iloc[0]["position_y"]
        ], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_frame = 0
        self.agent_pos = np.array([
            self.real_data.iloc[0]["position_x"],
            self.real_data.iloc[0]["position_y"]
        ], dtype=np.float32)
        obs = self._get_obs()
        return obs, {}

    def _get_obs(self):
        # Top pozisyonu
        ball_pos = self.ball_data.iloc[min(self.current_frame, len(self.ball_data) - 1)][["position_x", "position_y"]].values
        
        # Rakip oyuncular pozisyonu (2 tane olmalı)
        opp_pos = []
        for df in self.opp_data:
            idx = min(self.current_frame, len(df) - 1)
            opp_pos.extend(df.iloc[idx][["position_x", "position_y"]].values)
        
        return np.concatenate([self.agent_pos, ball_pos, opp_pos]).astype(np.float32)

    def step(self, action):
        # Hareket haritası
        move_map = {
            0: np.array([0, 0]),
            1: np.array([0, 1]),
            2: np.array([1, 0]),
            3: np.array([0, -1]),
            4: np.array([-1, 0]),
            5: np.array([1, 1]),
            6: np.array([1, -1]),
            7: np.array([-1, -1]),
            8: np.array([-1, 1])
        }
        
        # Agent pozisyonunu güncelle
        action = int(action)  
        self.agent_pos += move_map[action] * 10
        
        # Ödül: gerçek oyuncuya yakın olma
        idx_real = min(self.current_frame, len(self.real_data) - 1)
        real_pos = self.real_data.iloc[idx_real][["position_x", "position_y"]].values
        pos_error = np.linalg.norm(self.agent_pos - real_pos)
        reward = -pos_error
        
        # Frame ilerlet
        self.current_frame += 1
        terminated = self.current_frame >= len(self.real_data) - 1
        truncated = False
        
        return self._get_obs(), reward, terminated, truncated, {}

# -----------------------------
# Örnek kullanım
# -----------------------------
real_player_df = pd.read_csv("../data/players/player_2/tracker_2_clean.csv")
ball_df = pd.read_csv("../data/ball/ball_clean.csv")
opp1_df = pd.read_csv("../data/players/player_1/tracker_1_clean.csv")
opp2_df = pd.read_csv("../data/players/player_3/tracker_14_clean.csv")

env = SoccerImitationEnv(real_player_df, ball_df, [opp1_df, opp2_df])

model = PPO("MlpPolicy", env, verbose=1)
model.learn(total_timesteps=50000)

# Kayıt klasörü
save_dir = "../models"

# Eğer klasör yoksa oluştur
os.makedirs(save_dir, exist_ok=True)

# Zaman damgası ekle
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
model_filename = f"soccer_ppo_agent_{timestamp}"

# Kaydet
model.save(os.path.join(save_dir, model_filename))
print(f"✅ Model kaydedildi: {model_filename}")