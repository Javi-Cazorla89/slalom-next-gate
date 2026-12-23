"""Turns the raw results into the numbers of the paper.

    python analysis.py hopper       prints the results of the Hopper runs
    python analysis.py pilot        checks the pilot against the rule in PLAN.md
    python analysis.py main         prints the results of the main experiment and saves them in results/main.csv

bootstrap_ci and diff_ci are the functions of Lab 8."""
import csv
import sys

import numpy as np
from scipy import stats

from slalom import GATES, GRIP, SPACINGS, SPEED, VIEWS
from train import unseen_courses

SEEDS = {"pilot": range(100, 103), "main": range(20)}


def bootstrap_ci(x, statistic=np.mean, level=0.95, seed=0):
    """A 95% bootstrap confidence interval for a statistic of the runs, as (low, high). The runs are resampled with
    replacement 10,000 times; the interval holds the middle 95% of the statistic over those resamples."""
    x = np.asarray(x, dtype=float)
    if np.ptp(x) == 0:
        return float(x[0]), float(x[0])
    res = stats.bootstrap((x,), statistic, confidence_level=level, n_resamples=10000, method="percentile",
                          random_state=np.random.default_rng(seed))
    return float(res.confidence_interval.low), float(res.confidence_interval.high)


def diff_ci(a, b, seed=0):
    """The difference of the means, mean(b) minus mean(a), and its 95% bootstrap interval."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    rng = np.random.default_rng(seed)
    boots = [rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(10000)]
    return float(b.mean() - a.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def read(name):
    """A file of raw results, with its columns by name."""
    return np.genfromtxt(f"results/raw/{name}.csv", delimiter=",", names=True)


def finished(stage):
    """The percentage of unseen courses that each run finished, for each agent as an array [training seed, spacing]."""
    percent = {}
    for view in VIEWS:
        runs = [read(f"{stage}_{view}_seed{seed}_test") for seed in SEEDS[stage]]
        percent[view] = np.array([[100 * np.mean(run["gates"][run["spacing"] == s] == GATES) for s in SPACINGS] for run in runs])
    return percent


def within_reach(stage, spacing):
    """How well placed the skier is on leaving gate 2: the percentage of unseen courses on which gate 3 is then within
    reach, for each run. It is within reach if full steer, ut + at^2/2, covers the distance d to its nearer edge. This is
    L_min <= spacing, but it also works when the skier is already level with gate 3: d is then negative and L_min may not
    exist. Missing gate 1 or gate 2 counts as out of reach."""
    t = spacing / SPEED
    courses = np.array(unseen_courses(stage))               # [course, gate, (centre, half-width)]
    two, three = courses[:, 1], courses[:, 2]
    side = np.sign(three[:, 0] - two[:, 0])
    percent = {}
    for view in VIEWS:
        percent[view] = []
        for seed in SEEDS[stage]:
            run = read(f"{stage}_{view}_seed{seed}_test")
            run = run[run["spacing"] == spacing]
            d = side * (three[:, 0] - run["x_gate2"]) - three[:, 1]
            reach = side * run["u_gate2"] * t + GRIP * t ** 2 / 2 >= d
            percent[view].append(100 * np.mean(reach & (run["gates"] > 1)))
        percent[view] = np.array(percent[view])
    return percent


def hopper_curves():
    """The Hopper runs: the training steps at each test, and the mean return of each run at each test as an array
    [training seed, test] for TD3 and for DDPG."""
    curves = {}
    for method in ("TD3", "DDPG"):
        runs = [read(f"hopper_{method}_seed{seed}") for seed in range(5)]
        curves[method] = np.array([run["return_"].reshape(-1, 10).mean(axis=1) for run in runs])     # ten test episodes
    return np.unique(runs[0]["step"]), curves                   # numpy renames the column "return" to "return_"


def hopper_results():
    """The mean return of the Hopper runs at the last test, and TD3 less DDPG: first with the runs paired by training seed,
    then not paired. For scale, also the mean return of random actions from the same ten starts."""
    td3, ddpg = (returns[:, -1] for returns in hopper_curves()[1].values())
    pairs = ("TD3", td3), ("DDPG", ddpg), ("TD3 - DDPG, paired", td3 - ddpg)
    rows = [(name, x.mean(), *bootstrap_ci(x)) for name, x in pairs] + [("TD3 - DDPG, not paired", *diff_ci(ddpg, td3))]
    for name, mean, low, high in rows:
        print(f"{name:25s} {mean:7.1f}  [{low:.1f}, {high:.1f}]")
    print(f"{'random actions':25s} {read('hopper_random_seed3000')['return_'].mean():7.1f}")


def check_pilot():
    """The pilot passes if at least two of the three runs of every agent finish 90% of the unseen courses at 24 m."""
    for view, percent in finished("pilot").items():
        longest = percent[:, -1]
        print(view, "finished at 24 m:", longest, "pass" if sum(longest >= 90) >= 2 else "FAIL")


def main_results():
    """Every number of the main experiment: the mean over the 20 runs and its 95% interval. A difference is taken between
    the two runs with the same training seed."""
    percent, reach = finished("main"), within_reach("main", 12.0)
    a, b, c = percent.values()
    short, long = list(SPACINGS).index(12.0), list(SPACINGS).index(24.0)
    gain = b - a
    numbers = [("primary: B - A at 12 m", gain[:, short]),
               ("primary: B - A at 12 m less B - A at 24 m", gain[:, short] - gain[:, long])]
    for j, s in enumerate(SPACINGS):
        numbers += [(f"{view} finished at {s:g} m", percent[view][:, j]) for view in VIEWS]
        numbers += [(f"B - A at {s:g} m", gain[:, j]), (f"C - B at {s:g} m", (c - b)[:, j])]
    numbers += [(f"{view} gate 3 within reach at 12 m", reach[view]) for view in VIEWS]
    numbers += [("B - A gate 3 within reach at 12 m", reach["B"] - reach["A"])]
    with open("results/main.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["number", "mean", "low", "high"])
        for name, x in numbers:
            row = [round(float(v), 2) for v in (x.mean(), *bootstrap_ci(x))]
            out.writerow([name, *row])
            print(f"{name:45s} {row[0]:7.2f}  [{row[1]:.2f}, {row[2]:.2f}]")
    for view in VIEWS:
        print(view, "runs that failed (under half the courses at 24 m):", sum(percent[view][:, long] < 50))


if __name__ == "__main__":
    {"hopper": hopper_results, "pilot": check_pilot, "main": main_results}[sys.argv[1]]()
