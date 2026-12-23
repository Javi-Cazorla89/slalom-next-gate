"""Trains one agent with TD3 and tests it on courses it has never seen.

    python train.py pilot A 100         the pilot, agent A, training seed 100
    python train.py main B 7            the main experiment, agent B, training seed 7

make_agent, agent_settings, versions and train_and_test follow the functions of Lab 8. No result is ever overwritten: to
repeat a run, move its files away first, or the script stops at the end."""
import csv
import json
import platform
import sys
import time

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise

from slalom import DT, GATES, SPACINGS, STRIDE, VIEWS, Slalom, course

STEPS = 1_024_000                               # decisions in each training run
TEST_EVERY = 102_400                            # decisions between two points of the learning curve
HIDDEN, NOISE_SD, RANDOM_STEPS = [64, 64], 0.15, 10_000    # Lab 8's network and noise; random steers for the first 1%
COURSES = {"curve": (1, 20), "pilot": (2, 100), "main": (3, 400)}       # random seed and number of unseen courses


def unseen_courses(name):
    """The test courses called name, the same every time. Each course is used at every spacing."""
    seed, number = COURSES[name]
    rng = np.random.default_rng([2027, seed])           # 2027 keeps these courses apart from the training courses
    return [course(rng) for _ in range(number)]


def make_agent(view, seed):
    """A TD3 agent of Stable-Baselines3 that sees the given view. Every setting that is not named here is the library's
    default."""
    noise = NormalActionNoise(mean=np.zeros(1), sigma=NOISE_SD * np.ones(1))
    return TD3("MlpPolicy", Slalom(view), seed=seed, action_noise=noise, learning_starts=RANDOM_STEPS, device="cpu",
               policy_kwargs={"net_arch": HIDDEN})


def descend(agent, env, gates, spacing):
    """One descent without exploration noise. Returns the number of gates cleared and the path, a list of (time,
    sideways position, sideways speed) at the start and after each decision."""
    seen, _ = env.reset(options=(gates, spacing))
    path, missed, finished = [(0.0, env.x, env.u)], False, False
    while not (missed or finished):
        action, _ = agent.predict(seen, deterministic=True)
        seen, _, missed, finished, _ = env.step(action)
        path.append((len(path) * DT, env.x, env.u))
    return env.gate, path


def test(agent, view, name):
    """Tests the agent on the courses called name at every spacing. Returns one row for each descent: the spacing, the
    course, the gates cleared, and the sideways position and speed on passing gate 2 (or gate 1, if that was missed)."""
    env, rows = Slalom(view), []
    for spacing in SPACINGS:
        for i, gates in enumerate(unseen_courses(name)):
            cleared, path = descend(agent, env, gates, spacing)
            _, x, u = path[min(round(2 * spacing / STRIDE), len(path) - 1)]
            rows.append([spacing, i, cleared, round(x, 4), round(u, 4)])
    return rows


def agent_settings(agent):
    """Every setting of the agent that the results depend on, read from the agent itself."""
    return {"algorithm": type(agent).__name__, "learning_rate": agent.learning_rate, "gamma": agent.gamma, "tau": agent.tau,
            "batch_size": agent.batch_size, "buffer_size": agent.buffer_size, "learning_starts": agent.learning_starts,
            "train_freq": agent.train_freq.frequency, "gradient_steps": agent.gradient_steps,
            "policy_delay": agent.policy_delay, "hidden": agent.policy.net_arch, "action_noise": repr(agent.action_noise),
            "target_policy_noise": agent.target_policy_noise, "target_noise_clip": agent.target_noise_clip,
            "n_critics": agent.policy.critic.n_critics}


def versions():
    """The software and the hardware of this run."""
    return {"python": platform.python_version(), "torch": torch.__version__, "gymnasium": gymnasium.__version__,
            "numpy": np.__version__, "stable_baselines3": stable_baselines3.__version__,
            "processor": platform.processor(), "system": platform.system()}


def write_csv(name, header, rows):
    """Writes raw results. Mode "x" stops with an error if the file is already there, so no result is overwritten."""
    with open(f"results/raw/{name}.csv", "x", newline="") as f:
        csv.writer(f).writerows([header, *rows])


def train_and_test(stage, view, seed):
    """Trains one agent, tests it as it learns, and tests the final agent on all the unseen courses of the stage."""
    torch.set_num_threads(1)
    start, name = time.time(), f"{stage}_{view}_seed{seed}"
    agent, curve = make_agent(view, seed), []
    while agent.num_timesteps < STEPS:
        agent.learn(TEST_EVERY, reset_num_timesteps=False)
        rows = test(agent, view, "curve")
        curve += [[agent.num_timesteps, s, np.mean([r[2] == GATES for r in rows if r[0] == s])] for s in SPACINGS]
        print(name, agent.num_timesteps, f"{time.time() - start:.0f} s", flush=True)
    write_csv(name + "_curve", ["step", "spacing", "finished"], curve)
    write_csv(name + "_test", ["spacing", "course", "gates", "x_gate2", "u_gate2"], test(agent, view, stage))
    write_csv(name + "_path", ["time", "x", "u"], descend(agent, Slalom(view), unseen_courses(stage)[0], 12.0)[1])
    agent.save(f"models/{name}")
    config = {"stage": stage, "view": view, "sees": VIEWS[view], "seed": seed, "settings": agent_settings(agent),
              "steps": STEPS, "test_every": TEST_EVERY, "spacings": list(SPACINGS), "test_courses": COURSES,
              "seconds": round(time.time() - start), "versions": versions(), "date": time.strftime("%Y-%m-%d %H:%M")}
    with open(f"configs/{name}.json", "x") as f:
        json.dump(config, f, indent=2)


if __name__ == "__main__":
    train_and_test(sys.argv[1], sys.argv[2], int(sys.argv[3]))
