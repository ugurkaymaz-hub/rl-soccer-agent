import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
import os
from datetime import datetime
from stable_baselines3.common.monitor import Monitor



class SoccerImitationEnv(gym.Env):
    def __init__(self, real_data, ball_data, opp_data):
        super(SoccerImitationEnv, self).__init__()
        
        self.real_data = real_data  # Taklit edilecek gerçek oyuncu
        self.ball_data = ball_data  # Top verisi
        self.opp_data = opp_data    # Rakip oyuncular listesi (2 tane olmalı)
        self.current_frame = 0
        
        # Observation: [agent_x, agent_y, ball_x, ball_y, opp1_x, opp1_y, opp2_x, opp2_y]

        self.observation_space = spaces.Box(
            low=-4000, high=4000, shape=(8,), dtype=np.float32
        )
        
        self.action_space = spaces.Box(
            low=np.array([-1.0, -1.0, -180.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 180.0], dtype=np.float32),
            dtype=np.float32
        )
        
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
        # Continuous action: [x_direction, y_direction, rotation_angle]
        x_dir = float(action[0])      # -1 ile 1 arası
        y_dir = float(action[1])      # -1 ile 1 arası
        rotation = float(action[2])   # -180 ile 180 arası (şimdilik kullanmayabilirsin)

        # Normalize edilirse daha düzgün olur (opsiyonel)
        # vec = np.array([x_dir, y_dir], dtype=np.float32)
        # norm = np.linalg.norm(vec)
        # if norm > 1:
        #     vec /= norm
        # x_dir, y_dir = vec

        # Pozisyonu güncelle
        speed = 50.0
        self.agent_pos[0] += x_dir * speed
        self.agent_pos[1] += y_dir * speed

        # Ödül: gerçek oyuncuya yakın olma
        # Maksimum mesafe (saha boyutu)
        max_distance = 4000

        # Gerçek oyuncu pozisyonu
        idx_real = min(self.current_frame, len(self.real_data) - 1)
        real_pos = self.real_data.iloc[idx_real][["position_x", "position_y"]].values

        # Mesafe hatası
        pos_error = np.linalg.norm(self.agent_pos - real_pos)

        if pos_error > 500:
            speed = 200.0  # uzaksa hızlı
        elif pos_error > 100:
            speed = 100.0  # orta mesafede orta hız
        else:
            speed = 20.0   # çok yakınsa yavaş

        # Normalize edilmiş negatif ödül
        dist_reward = -(pos_error / max_distance)  # -1 ile 0 arası

        # Hedefe çok yakınsa bonus
        if pos_error < 100:  # 100 birimden az fark varsa
            close_bonus = 0.05
        else:
            close_bonus = 0.0

        # Nihai ödül
        reward = dist_reward + close_bonus
        reward = np.clip(reward, -1, 1)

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


log_dir = "../logs/"
os.makedirs(log_dir, exist_ok=True)

# Zaman damgası
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

# Monitor log dosyası (timestamp'lı)
monitor_filename = os.path.join(log_dir, f"monitor_{timestamp}")

# Orijinal env
env = SoccerImitationEnv(real_player_df, ball_df, [opp1_df, opp2_df])

# Monitor ile sar (EĞİTİM ÖNCESİ)
env = Monitor(env, filename=monitor_filename)

# PPO modelini başlat
model = PPO(
    "MlpPolicy",
    env,
    verbose=1
)

# Eğit
model.learn(total_timesteps=50000, tb_log_name="soccer_imitation")

# Model kayıt klasörü
save_dir = "../models"
os.makedirs(save_dir, exist_ok=True)

# Model dosya adı
model_filename = f"soccer_ppo_agent_{timestamp}"

# Kaydet
model.save(os.path.join(save_dir, model_filename))
print(f"✅ Model kaydedildi: {model_filename}")
print(f"✅ Monitor log kaydedildi: {monitor_filename}")
