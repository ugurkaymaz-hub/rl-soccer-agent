🧠 Soccer PPO Agent

Taklit öğrenme yaklaşımıyla, gerçek oyuncu davranışlarına benzer hareketler yapan bir PPO (Proximal Policy Optimization) ajanı geliştirildi.

⸻
🚀 Proje Amacı

Bu projede amaç, bir futbol oyuncusunun gerçek verilerinden yola çıkarak onun hareketlerine benzer şekilde davranan bir RL agent (taklit eden ajan) eğitmek ve görselleştirmektir.


⸻


📁 env/
    └── soccer_env.py        # Gym tabanlı özel ortam (env) tanımı

📁 training/
    └── ppo_model.py         # PPO modelinin eğitildiği dosya

📁 models/
    └── soccer_ppo_agent_*.zip   # Eğitilen model çıktıları

📁 visualization/
    └── visualize.py         # Eğitilen ajan görselleştirilir

.gitignore
requirements.txt
README.md

⸻

⚙️ Kullanılan Teknolojiler
	•	Python
	•	Gymnasium
	•	Stable-Baselines3 (PPO)
	•	NumPy
	•	Matplotlib


🧪 Nasıl Çalıştırılır?

python -m venv rl-env
source rl-env/bin/activate
pip install -r requirements.txt

Modeli Eğit.
python training/ppo_model.py


Yada direkt training_model.ipynb dosyası üzerinden takip edebilirsiniz.
