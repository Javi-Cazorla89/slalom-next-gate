# How much does a skier need to know about the next gate?

Coursework for Reinforcement Learning for Bioengineers (BIOE70077), Imperial College London, 2026–27. The online repository is https://github.com/Javi-Cazorla89/slalom-next-gate, and its tag `submission` matches the paper.

**Question.** How much does a skier need to know about the next gate, and how does this depend on the distance between gates?

I trained three kinds of TD3 agent, 20 of each, to ski a simulated slalom with ten gates at 16 m/s. They differ only in what they can see.

| Agent | What it sees |
| --- | --- |
| A: Reactive | Its own sideways speed, and the position and width of the current gate |
| B: Direction | The same, plus whether the next gate is to the left or right of the current one |
| C: Full preview | The same as B, plus the exact position and width of the next gate |

The main measure is the percentage of 400 unseen courses that an agent finishes, at each gate spacing from 9 to 24 m. The primary comparison is B against A, which is the baseline. The design and this comparison were fixed in [PLAN.md](PLAN.md) before the main runs.

## Files

| File | What it is |
| --- | --- |
| `PLAN.md` | My plan, and the decisions that I made after it |
| `slalom.py` | The simulator and the three views |
| `train.py` | Trains one agent and tests it on unseen courses |
| `hopper.py` | The published result: TD3 against DDPG on Hopper |
| `best.py` | Works out how a perfect skier would do with each view, without any training |
| `analysis.py` | Turns the raw results into the numbers of the paper |
| `figures.py` | Draws the six figures |
| `test_slalom.py` | Checks of the simulator and of `best.py` |
| `configs/` | One file for each run, with its settings, seed, versions and time taken |
| `results/` | The raw results of every run (in `raw/`), and the tables that `analysis.py` and `best.py` save |
| `figures/` | The six figures |
| `requirements.txt` | The exact versions of the packages |

## Set up

You need Conda. From this folder:

```sh
conda create -n slalom python=3.11
conda activate slalom
python -m pip install -r requirements.txt
python -m pytest -q
```

The last command should end with `9 passed`. There is no dataset to download, as the slalom is in `slalom.py` and Hopper comes with Gymnasium.

This README was tested in a new environment on 26 December 2026, apart from the loops that repeat all the runs. The numbers, the figures and one training run (agent A, training seed 0) came out identical.

## Make the figures and tables again

These commands start from the saved raw results, so they need no training. The first six take about a minute together.

| Command | What it gives |
| --- | --- |
| `python analysis.py hopper` | The results of the Hopper runs (Section 5.1 of the paper) |
| `python analysis.py pilot` | The check of the pilot at 24 m (Section 4.2) |
| `python analysis.py main` | The main results, also saved in `results/main.csv`, and the first row of Table 5 |
| `python analysis.py table` | The rows of Table 4. It reads `results/main.csv`, so run `python analysis.py main` first |
| `python analysis.py text` | The other rows of Table 5 and the other numbers in the text |
| `python figures.py` | Figures 1 to 6, in `figures/` |
| `python best.py` | How a perfect skier would do, saved in `results/best.csv`. About 3 minutes |
| `python best.py fine` | The same on a grid twice as fine, saved in `results/best_fine.csv`, to check how exact the calculation is. 20 to 25 minutes |

| Figure or table | Made from |
| --- | --- |
| Figures 1 and 2 | The simulator and the physics, no results |
| Figure 3 | `results/raw/hopper_full_*.csv`, and the published values in `analysis.py` |
| Figure 4 | `results/raw/main_*_test.csv` and `results/best.csv` |
| Figure 5 | `results/raw/main_*_path.csv` |
| Figure 6 | `results/raw/main_*_curve.csv` |
| Table 4 | `results/main.csv` and `results/best.csv` |
| Table 5 | `results/raw/main_*_test.csv` |

Tables 1 to 3 compare earlier studies, the three views and the settings, so no script makes them. The settings can be checked in `configs/`. Git may show the PDFs of the figures as changed, as each one holds the date on which it was drawn.

## Run the experiments again

Repeating a run with the same training seed on the same computer gives the same results. The date and the time taken in `configs/` change. I checked this on 24 December 2026 for training seed 0 of each slalom agent and for the first 300,000 steps of ten Hopper runs (TD3 and DDPG, training seeds 0 to 4). On another computer, small rounding differences can grow during the training, so a single run can end differently. In that case, compare the means over all runs.

A saved run is never overwritten, but the scripts only check this at the end of the training, when they save the files. So first move the files of the runs that you want to repeat out of `results/raw/` and `configs/`, but keep the two folders, as the scripts do not make them.

To check a single run, for example, move `configs/main_A_seed0.json` and the three files `results/raw/main_A_seed0_*.csv`, run `python train.py main A 0` (15 to 20 minutes) and compare the new files with the old ones.

The loops below repeat all runs except ten shorter Hopper runs, which are the same as the first 300,000 steps of the full ones. Keep the files of these ten (`hopper_TD3_*` and `hopper_DDPG_*`), as `python analysis.py text` reads them. The loops need the shell of macOS or Linux, and the number after `-P` is how many runs train at once.

The published result, TD3 against DDPG on Hopper: 30 runs, training seeds 0 to 9. They print nothing while they train. The second command tests random actions, for scale.

```sh
for method in TD3 DDPG DDPG_episode; do for seed in $(seq 0 9); do echo $method $seed; done; done | xargs -P 6 -L 1 python hopper.py
python hopper.py random 3000
```

The pilot: 9 runs, training seeds 100 to 102.

```sh
for seed in 100 101 102; do for agent in A B C; do echo pilot $agent $seed; done; done | xargs -P 5 -L 1 python train.py
python analysis.py pilot
```

The main experiment, with A as the baseline: 60 runs, training seeds 0 to 19.

```sh
for seed in $(seq 0 19); do for agent in A B C; do echo main $agent $seed; done; done | xargs -P 6 -L 1 python train.py
```

Then run the commands of the section above again. The trained agents are not included, but `train.py` saves its agents in `models/` when a run is repeated.

I ran everything on the processor of a MacBook Air (Apple M4, 10 cores, 16 GB of memory).

| Runs | At once | Time for one run | Time for all |
| --- | --- | --- | --- |
| 10 Hopper runs of 300,000 steps | 2 | 9 to 20 minutes | about 70 minutes |
| 30 Hopper runs of 1,000,000 steps | 6 | 63 to 125 minutes | about 6.9 hours |
| 9 pilot runs | 4 to 5 | 26 to 65 minutes, partly on battery | about 1.5 hours |
| 60 main runs | 6 | 30 to 39 minutes | about 5.7 hours |

The settings are the same for all three agents. They are at the top of `train.py` and in each file of `configs/`: two hidden layers of 64 units, 1,024,000 training steps, 10,000 random steps first, and exploration noise with a standard deviation of 0.15. Everything else is the default of Stable-Baselines3 2.9.2. The Hopper runs use the settings of Fujimoto et al. (2018), which are in `hopper.py` and `configs/`: two hidden layers of 400 and 300 units, mini-batches of 100, 1,000 random steps first, and exploration noise with a standard deviation of 0.1. `DDPG_episode` is DDPG with all the updates of an episode at its end, as in the code that the authors released in 2018 ([sfujim/TD3](https://github.com/sfujim/TD3/tree/25dfc0a), commit 25dfc0a).

## What is mine and what is not

**Source paper.** S. Fujimoto, H. van Hoof and D. Meger, [Addressing Function Approximation Error in Actor-Critic Methods](https://proceedings.mlr.press/v80/fujimoto18a.html), ICML 2018. I repeat TD3 and "our DDPG" from Figure 5(b) at full scale, with ten training seeds and 1,000,000 steps, but on Hopper-v5 instead of Hopper-v1. The final numbers are compared with their Table 2, where "our DDPG" is called AHE.

**Source code.** [Stable-Baselines3, release v2.9.2](https://github.com/DLR-RM/stable-baselines3/releases/tag/v2.9.2) (MIT licence), cited as Raffin et al. (2021), [JMLR 22(268)](https://jmlr.org/papers/v22/20-1364.html). I use its TD3 and DDPG unchanged.

**From the module.** The way runs are set up, recorded, summarised and plotted follows Lab 8 of BIOE70077, *From Tools to Analysis*. `bootstrap_ci`, `diff_ci`, `_style` and `_save` are its functions, and `make_agent`, `agent_settings`, `versions` and `train_and_test` in `train.py` are adapted from it. The slalom agents also have its network size and exploration noise. The lab is teaching material and does not name a licence.

**From my earlier work.** `hopper.py` is a shorter version of the code of the first project that I started for this coursework and did not hand in, with `DDPG_episode` added. That project had ten Hopper runs of 300,000 steps, with five training seeds. I repeated them on 24 December 2026 with identical results (`hopper_TD3_*` and `hopper_DDPG_*` in `results/raw/`), and then trained the 30 runs of the paper (`hopper_full_*`). The slalom also had an earlier version. The three views, the steering limit, the number of gates, their widths and sideways distances, the training length and the numbers of training runs and test courses are the same as there, and 16 m/s was one of its two test speeds. All the slalom runs here are new.

**My contribution.** The comparison of three amounts of information about the next gate, the measurement of how its value changes with the gate spacing, and the link between the results and the physics of a turn. The code of the slalom simulator and of the perfect skier is new.

Gymnasium 1.2.3 ([Towers et al., 2025](https://doi.org/10.52202/085713-4916)) is under the MIT licence and MuJoCo 3.17.0 ([Todorov et al., 2012](https://doi.org/10.1109/IROS.2012.6386109)) is under Apache 2.0.

## Limitations

- The skier is a point on a smooth slope with a constant downhill speed. There is no snow and no balance, and the skier reacts at once, which a person cannot do.
- The gate spacings only have meaning for this speed (16 m/s) and this steering limit (13 m/s²). They are not distances for a real slalom.
- All gates of a course have the same spacing, and each one is to the left or right of the previous one with equal chance. In a real slalom the turns mostly alternate and racers can study the course before the race, so the direction is probably worth less there.
- I only used one algorithm with one group of settings. Below 12 m it is still open whether the exact position helps.
- On Hopper, my DDPG scores higher than the published one and I do not know why. The slalom only uses TD3.

## Use of AI and collaboration

| Tool | Publisher | What it did |
| --- | --- | --- |
| [Claude Code](https://claude.com/claude-code) 2.1.355 and 2.1.358 with Claude Opus 5.6 (three of its subagents used Claude Haiku 5.5) | Anthropic | Wrote the simulator, its tests, the training script, the analysis, the perfect skier calculation and the figures from my plan. Shortened and extended `hopper.py`. Started the training runs on my laptop. Made the commits and set up the online repository. Discussed the design and the analysis with me. Searched the web for related papers. Checked the design, the code, the numbers and the sources. Drafted and checked the paper and this README, and tested its commands. Its subagents did part of the searching and the checking |
| PubMed MCP server, in the [`healthcare` plugin](https://github.com/anthropics/healthcare) 3.0.2 for Claude Code | Anthropic | Searched for papers and gave the text of Billington et al. (2013), Kaufmann et al. (2023), Reid et al. (2020) and Jansen and Fajen (2024, 2025), and the abstract of Decroix et al. (2017) |
| [Consensus](https://consensus.app) MCP server, in the [`bio-research` plugin](https://github.com/anthropics/knowledge-work-plugins) 1.2.0 for Claude Code | Consensus (the plugin is by Anthropic) | Searched for related papers |
| [Claude](https://claude.ai/) with Claude Opus 5.5 | Anthropic | Helped me to plan the first project that I started for this coursework, and drafted its first code |
| [Codex](https://openai.com/codex/) 26.519.81530 with GPT-6.3 Astra | OpenAI | Checked the plan of that first project and wrote the rest of its code. `hopper.py` is based on its Hopper part. Also suggested other topics and compared the options, including my idea of skiing |
| [Codex](https://openai.com/codex/) 0.177.4 to 0.179.0 with GPT-6.3 Astra | OpenAI | Planning, code, runs, analysis and writing of the earlier version of the slalom |
| Claude Code 2.1.354 with Claude Opus 5.6 and the same two plugins | Anthropic | Searched the literature for the earlier version of the slalom, and checked and revised it |

The question, the three agents, the primary comparison and the link to the physics come from my own plan (sections 1 to 10 of `PLAN.md`), and I made the decisions on the design and the analysis myself.

I confirm that the submitted work is my own and that every reported result comes from my own logged runs. I worked alone on this project.
