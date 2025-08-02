#Eğittiğimiz ajanı test ediyoruz ve görselleştiiryoruz.
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation , FFMpegWriter
from stable_baselines3 import PPO
from training.ppo_model import SoccerImitationEnv


real_player_df = pd.read_csv("data/players/player_2/tracker_2_clean.csv")
ball_df = pd.read_csv("data/ball/ball_clean.csv")
opp1_df = pd.read_csv("data/players/player_1/tracker_1_clean.csv")
opp2_df = pd.read_csv("data/players/player_3/tracker_14_clean.csv")


env = SoccerImitationEnv(real_player_df, ball_df, [opp1_df, opp2_df])
# Eğitilmiş modeli yükle
model = PPO.load("soccer_ppo_agent", env=env)


# Ortamı yeniden başlat
obs, _ = env.reset()
agent_positions = []
real_positions = []

def update(frame):
    global obs
    plt.cla()  # eski çizimi temizle
    
    # PPO'dan aksiyon al
    action, _ = model.predict(obs, deterministic=True)
    action = int(action)  # ekle
    obs, reward, terminated, truncated, _ = env.step(action)
    
    # Agent ve gerçek oyuncu pozisyonlarını kaydet
    agent_positions.append(env.agent_pos.copy())
    idx_real = min(env.current_frame, len(env.real_data)-1)
    real_pos = env.real_data.iloc[idx_real][["position_x", "position_y"]].values
    real_positions.append(real_pos)
    
    # Top pozisyonu
    idx_ball = min(env.current_frame, len(env.ball_data)-1)
    ball_pos = env.ball_data.iloc[idx_ball][["position_x", "position_y"]].values
    
    # Rakipler
    opp_positions = []
    for df in env.opp_data:
        idx_opp = min(env.current_frame, len(df)-1)
        opp_positions.append(df.iloc[idx_opp][["position_x", "position_y"]].values)
    
    # Çizim
    plt.scatter(real_pos[0], real_pos[1], c="g", label="Gerçek Oyuncu", s=50)
    plt.scatter(env.agent_pos[0], env.agent_pos[1], c="r", label="Agent", s=50)
    plt.scatter(ball_pos[0], ball_pos[1], c="b", label="Top", s=50)
    for pos in opp_positions:
        plt.scatter(pos[0], pos[1], c="gray", s=40)
    
    plt.xlim(-4000, 4000)  # saha boyutuna göre ayarla
    plt.ylim(-4000, 4000)
    plt.legend(loc="upper right")
    plt.title(f"Frame: {frame}")

# Animasyonu çalıştır
fps = 25
ani = FuncAnimation(plt.gcf(), update, frames=300, interval=40)  # 25 FPS
# MP4 olarak kaydet
writer = FFMpegWriter(fps=fps, metadata=dict(artist='RL Agent'), bitrate=1800)
ani.save("soccer_agent.mp4", writer=writer)

print("✅ Video kaydedildi: soccer_agent.mp4")