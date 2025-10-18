import gymnasium as gym

import stable_baselines3 as SB3
from stable_baselines3.ppo import PPO
import stable_baselines3.common as utils

import torch

env = gym.make("CartPole-v1", render_mode="human")

model = PPO("MlpPolicy", env, verbose=1, device="cpu")
print("dfdfd")
model.learn(total_timesteps=1_000)
print("ffjggjjg")

vec_env = model.get_env()
obs = vec_env.reset()
cum_reward = 0

for i in range(100000):
    action, _states = model.predict(obs, deterministic=True)
    obs, reward, done, info = vec_env.step(action)
    # print("reward: ", reward)
    # vec_env.render()
    # VecEnv resets automatically
    if done:
      print(f"{cum_reward} reward")
      break
    cum_reward += reward

env.close()
# print(f"{cum_reward} reward")
print("finish")