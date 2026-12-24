"""The published result: TD3 against DDPG on Hopper, after Fujimoto et al. (2018), Figure 5(b), at a smaller scale.

    python hopper.py TD3 0              trains TD3 with training seed 0 and tests it every 5,000 steps
    python hopper.py random 3000        ten episodes with random actions, for scale

This is a shorter version of the code of the first project that I started for this coursework. No result is ever
overwritten: to repeat a run, move its files away first, or the script stops at the end."""
import json
import sys
import time

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import DDPG, TD3
from stable_baselines3.common.noise import NormalActionNoise

from train import agent_settings, versions, write_csv

STEPS, TEST_EVERY = 300_000, 5_000              # the paper trains for 1,000,000 steps and tests every 5,000
STARTS = range(3000, 3010)                      # the random seeds of the ten test episodes


def make_agent(method, seed):
    """TD3 or DDPG of Stable-Baselines3 on Hopper, with the settings of Fujimoto et al. (2018), section 6.1."""
    noise = NormalActionNoise(mean=np.zeros(3), sigma=0.1 * np.ones(3))
    return {"TD3": TD3, "DDPG": DDPG}[method]("MlpPolicy", gym.make("Hopper-v5"), seed=seed, action_noise=noise,
                                              batch_size=100, learning_starts=1000, device="cpu",
                                              policy_kwargs={"net_arch": [400, 300]})


def test(agent, env):
    """One episode from each test start, without exploration noise. Returns rows of (start, return, length, fell, timed
    out)."""
    rows = []
    for start in STARTS:
        seen, _ = env.reset(seed=start)
        total, length, fell, timed_out = 0.0, 0, False, False
        while not (fell or timed_out):
            action, _ = agent.predict(seen, deterministic=True)
            seen, reward, fell, timed_out, _ = env.step(action)
            total, length = total + float(reward), length + 1
        rows.append([start, total, length, fell, timed_out])
    return rows


def train_and_test(method, seed, steps=STEPS):
    """Trains one agent and tests it every 5,000 steps. Returns the agent and one row for each test episode."""
    torch.set_num_threads(1)
    agent, env, rows = make_agent(method, seed), gym.make("Hopper-v5"), []
    while agent.num_timesteps < steps:
        agent.learn(TEST_EVERY, reset_num_timesteps=False)
        rows += [[method, seed, agent.num_timesteps, *row] for row in test(agent, env)]
    return agent, rows


def random_actions(seed):
    """One episode with random actions from each test start. Returns one row for each, like the tests of an agent."""
    env, rows = gym.make("Hopper-v5"), []
    for start in STARTS:
        env.reset(seed=start)
        env.action_space.seed(30_000 + start)
        total, length, fell, timed_out = 0.0, 0, False, False
        while not (fell or timed_out):
            _, reward, fell, timed_out, _ = env.step(env.action_space.sample())
            total, length = total + float(reward), length + 1
        rows.append(["random", seed, 0, start, total, length, fell, timed_out])
    return rows


if __name__ == "__main__":
    method, seed, start = sys.argv[1], int(sys.argv[2]), time.time()
    agent, rows = (None, random_actions(seed)) if method == "random" else train_and_test(method, seed)
    name = f"hopper_{method}_seed{seed}"
    write_csv(name, ["method", "seed", "step", "reset_seed", "return", "length", "terminated", "truncated"], rows)
    with open(f"configs/{name}.json", "x") as f:
        json.dump({"method": method, "seed": seed, "settings": agent and agent_settings(agent),
                   "steps": STEPS if agent else 0, "seconds": round(time.time() - start), "versions": versions()}, f, indent=2)
