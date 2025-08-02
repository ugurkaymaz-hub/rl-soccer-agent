# 750 frame tüm oyuncualrı ve topu dahil ederek davranışlar analiz edilecek.

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter

# === 1. VERİLERİ YÜKLE ===
p1 = pd.read_csv("players/player_1/tracker_1_clean.csv")
p2 = pd.read_csv("players/player_2/tracker_2_clean.csv")
p3 = pd.read_csv("players/player_3/tracker_14_clean.csv")
p4 = pd.read_csv("players/player_4/tracker_15_clean.csv")
ball = pd.read_csv("ball/ball_clean.csv")


# === 2. AYARLAR ===
total_frames = 750
fps = 25
interval = 1000 / fps  # ms

# === 3. FİGÜR ===
fig, ax = plt.subplots(figsize=(8, 5))

all_x = pd.concat([p1["position_x"], p2["position_x"], p3["position_x"], p4["position_x"], ball["position_x"]])
all_y = pd.concat([p1["position_y"], p2["position_y"], p3["position_y"], p4["position_y"], ball["position_y"]])

ax.set_xlim(all_x.min() - 1, all_x.max() + 1)
ax.set_ylim(all_y.min() - 1, all_y.max() + 1)

# === 4. FRAME GÜNCELLEME FONKSİYONU ===
def update(frame):
    ax.clear()
    ax.set_xlim(-4000, 4000)
    ax.set_ylim(-4000, 4000)
    ax.set_title(f"Frame: {frame} / {total_frames}")
    
    # Oyuncular
    ax.plot(p1["position_x"][:frame], p1["position_y"][:frame], 'g-', label="Oyuncu 1")
    ax.plot(p2["position_x"][:frame], p2["position_y"][:frame], 'b-', label="Oyuncu 2")
    ax.plot(p3["position_x"][:frame], p3["position_y"][:frame], 'm-', label="Oyuncu 3")
    ax.plot(p4["position_x"][:frame], p4["position_y"][:frame], 'c-', label="Oyuncu 4")
    
    # Top
    ax.plot(
        ball["position_x"][:frame],
        ball["position_y"][:frame],
        'ro',           # kırmızı daire
        markersize=1,   # küçük marker
        linestyle='None',  # çizgiyi kaldır
        label="Top"
    )    
    ax.legend(loc="upper right")

# === 5. ANİMASYON ===
ani = FuncAnimation(fig, update, frames=total_frames, interval=interval)

# === 6. MP4 KAYDETME ===
writer = FFMpegWriter(fps=fps, metadata=dict(artist='RL Analysis'), bitrate=1800)
ani.save("videos/players_and_ball_5.mp4", writer=writer)

plt.show()