
import os
import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import imageio
from stable_baselines3 import PPO
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import sys
sys.modules["gym"] = gym

# Make sure results/ folder exists
os.makedirs("results", exist_ok=True)

def load_tensorboard_values(path, tag):
    event_acc = EventAccumulator(path)
    event_acc.Reload()
    values = event_acc.Scalars(tag)
    steps = [v.step for v in values]
    vals = [v.value for v in values]
    return steps, vals

def get_tb_subdir(base_dir):
    subdirs = [os.path.join(base_dir, d) for d in os.listdir(base_dir) if d.startswith("PPO")]
    if not subdirs:
        return None
    return sorted(subdirs, key=lambda x: int(x.split("_")[-1]))[-1]

def create_gif(env_id, model, gif_path, max_steps=1000):
    env = gym.make(env_id, render_mode="rgb_array")
    obs, _ = env.reset()
    done = False
    frames = []
    step_count = 0
    while not done and step_count < max_steps:
        frame = env.render()
        frames.append(frame)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, truncated, _ = env.step(action)
        done = done or truncated
        step_count += 1
    env.close()
    imageio.mimsave(gif_path, frames, fps=30)
    print(f"✅ GIF saved: {gif_path}")

tasks = [
    {
        "name": "CartPole",
        "env_id": "CartPole-v1",
        "vanilla_model_path": "models/ppo_cartpole.zip",
        "tuned_model_path": "models/ppo_cartpole_tuned.zip",
        "log_dir": "models/ppo_tensorboard",
        "gif_path": "results/cartpole_tuned_demo.gif",
        "noise_data": {
            "labels": ['0.05', '0.1', '0.2', '0.3', '0.5'],
            "vanilla": [500.0, 332.7, 76.5, 33.4, 25.6],
            "tuned": [495.0, 454.1, 135.0, 59.0, 35.5]
        }
    },
    {
        "name": "LunarLander",
        "env_id": "LunarLander-v3",
        "vanilla_model_path": "models/ppo_lunarlander_vanilla.zip",
        "tuned_model_path": "models/ppo_lunarlander_tuned.zip",
        "log_dir": "models/ppo_lunar_tensorboard",
        "gif_path": "results/lunarlander_tuned_demo.gif",
        "noise_data": None
    }
]

metrics = {
    "train/entropy_loss": "Entropy Loss",
    "train/explained_variance": "Explained Variance",
    "train/loss": "Total Loss",
    "train/policy_gradient_loss": "Policy Gradient Loss",
    "train/value_loss": "Value Loss"
}

for task in tasks:
    print(f"🔍 Processing: {task['name']}")

    vanilla_model = PPO.load(task["vanilla_model_path"], device="cpu")
    tuned_model = PPO.load(task["tuned_model_path"], device="cpu")

    if task["noise_data"]:
        labels = task["noise_data"]["labels"]
        vanilla = task["noise_data"]["vanilla"]
        tuned = task["noise_data"]["tuned"]
        x = np.arange(len(labels))
        width = 0.35

        plt.figure(figsize=(8, 6))
        plt.bar(x - width/2, vanilla, width, label='Vanilla PPO')
        plt.bar(x + width/2, tuned, width, label='Tuned PPO')
        plt.ylabel('Mean Reward')
        plt.xlabel('Noise Level')
        plt.title(f'Robustness Comparison: {task["name"]}')
        plt.xticks(x, labels)
        plt.legend()
        plt.grid(True)
        plt.savefig(f"results/noise_comparison_{task['name'].lower()}.png")
        plt.close()

    tb_path = get_tb_subdir(task["log_dir"])
    if tb_path:
        # Automatically find tuned TB path from vanilla path
        tuned_tb_path = tb_path.replace("ppo_tensorboard", "ppo_tensorboard_tuned")                                .replace("ppo_lunar_tensorboard", "ppo_lunar_tuned_tensorboard")

        for tag, title in metrics.items():
            try:
                v_steps, v_vals = load_tensorboard_values(tb_path, tag)
                t_steps, t_vals = load_tensorboard_values(tuned_tb_path, tag)

                plt.figure(figsize=(8, 6))
                plt.plot(v_steps, v_vals, label="Vanilla PPO")
                plt.plot(t_steps, t_vals, label="Tuned PPO")
                plt.title(f"{title} Comparison - {task['name']}")
                plt.xlabel("Timesteps")
                plt.ylabel(title)
                plt.grid(True)
                plt.legend()
                filename = f"results/{tag.replace('/', '_').lower()}_{task['name'].lower()}.png"
                plt.savefig(filename)
                plt.close()
            except Exception as e:
                print(f"⚠️ Skipped TensorBoard metric '{tag}' for {task['name']}: {e}")

    create_gif(task["env_id"], tuned_model, task["gif_path"])
    create_gif(task["env_id"], vanilla_model, task["gif_path"].replace("_tuned", "_vanilla"))

print("\n🎉 verify.py completed for all environments! Results are in the results/ folder.")
