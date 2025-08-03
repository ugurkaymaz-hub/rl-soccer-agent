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
        
        self.real_data = real_data
        self.ball_data = ball_data
        self.opp_data = opp_data
        self.current_frame = 0
        
        # Observation space
        self.observation_space = spaces.Box(
            low=-4000, high=4000, shape=(8,), dtype=np.float32
        )
        
        # Action space: [x_direction, y_direction, rotation]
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
        
        # Fiziksel hareket değişkenleri
        self.velocity = np.zeros(2, dtype=np.float32)  # mevcut hız
        self.prev_action = np.zeros(3, dtype=np.float32)  # smooth için önceki aksiyon

        # Limitler
        self.max_speed = 50.0     # Frame başına maksimum hız (piksel)
        self.max_accel = 10.0     # Frame başına maksimum hız değişimi (ivme)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_frame = 0
        self.agent_pos = np.array([
            self.real_data.iloc[0]["position_x"],
            self.real_data.iloc[0]["position_y"]
        ], dtype=np.float32)
        self.velocity = np.zeros(2, dtype=np.float32)
        self.prev_action = np.zeros(3, dtype=np.float32)
        return self._get_obs(), {}

    def _get_obs(self):
        ball_pos = self.ball_data.iloc[min(self.current_frame, len(self.ball_data) - 1)][["position_x", "position_y"]].values
        opp_pos = []
        for df in self.opp_data:
            idx = min(self.current_frame, len(df) - 1)
            opp_pos.extend(df.iloc[idx][["position_x", "position_y"]].values)
        return np.concatenate([self.agent_pos, ball_pos, opp_pos]).astype(np.float32)

    def step(self, action):
        # Smooth action filtering
        alpha = 0.2
        smoothed_action = alpha * action + (1 - alpha) * self.prev_action
        self.prev_action = smoothed_action

        # Ayrıştır
        x_dir = float(smoothed_action[0])
        y_dir = float(smoothed_action[1])

        # Hareket vektörü
        move_vec = np.array([x_dir, y_dir], dtype=np.float32)

        # Normalize edelim (maksimum uzunluk = 1)
        norm = np.linalg.norm(move_vec)
        if norm > 0:
            move_vec /= norm

        # Sabit hız (futbolcunun max hızı)
        max_move_per_step = 30.0  # bir frame'de en fazla bu kadar hareket
        move_vec *= max_move_per_step

        # Pozisyonu güncelle
        self.agent_pos += move_vec

        # Gerçek oyuncu pozisyonu
        idx_real = min(self.current_frame, len(self.real_data) - 1)
        real_pos = self.real_data.iloc[idx_real][["position_x", "position_y"]].values
        pos_error = np.linalg.norm(self.agent_pos - real_pos)

        # Ödül
        max_distance = 4000
        dist_reward = -(pos_error / max_distance)
        close_bonus = 0.05 if pos_error < 100 else 0.0
        reward = np.clip(dist_reward + close_bonus, -1, 1)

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
