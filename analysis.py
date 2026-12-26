"""Turns the raw results into the numbers of the paper.

    python analysis.py hopper       prints the results of the Hopper runs
    python analysis.py pilot        checks the pilot against the rule in PLAN.md
    python analysis.py main         prints the results of the main experiment and saves them in results/main.csv
    python analysis.py table        prints the rows of the results table of the paper, in LaTeX
    python analysis.py text         prints the other numbers that the text of the paper quotes

bootstrap_ci and diff_ci are the functions of Lab 8."""
import csv
import sys
from decimal import ROUND_HALF_UP, Decimal

import numpy as np
from scipy import optimize, stats

from best import best
from slalom import DT, GATES, GRIP, SIDESTEP, SPACINGS, SPEED, STRIDE, VIEWS
from train import unseen_courses

SEEDS = {"pilot": range(100, 103), "main": range(20)}
PUBLISHED = {"TD3": 3304.75, "DDPG": 1061.77}   # Table 2 of Fujimoto et al. (2018), where this DDPG is called AHE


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
        percent[view] = np.array([[100 * np.mean(run["gates"][run["spacing"] == s] == GATES) for s in SPACINGS]
                                  for run in runs])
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
    """The Hopper runs: the mean return of each run at each of its 200 tests, as an array [training seed, test] for each
    method."""
    curves = {}
    for method in ("TD3", "DDPG", "DDPG_episode"):
        runs = [read(f"hopper_full_{method}_seed{seed}") for seed in range(10)]
        curves[method] = np.array([run["return_"].reshape(-1, 10).mean(axis=1) for run in runs])     # ten test episodes
    return curves                                               # numpy renames the column "return" to "return_"


def hopper_results():
    """The mean return of the Hopper runs over the last ten tests, next to the published values, and two differences
    between methods, without pairing the runs. For scale, also the mean return of random actions."""
    last = {method: curves[:, -10:].mean(axis=1) for method, curves in hopper_curves().items()}
    for method, x in last.items():
        print(f"{method:20s} {x.mean():7.1f}  [{', '.join(f'{end:.0f}' for end in bootstrap_ci(x))}]  runs:",
              *np.sort(x).round().astype(int))
    for name, x in PUBLISHED.items():
        print(f"{name + ' in the paper':20s} {x:7.1f}")
    for more, less in ("TD3", "DDPG"), ("DDPG_episode", "DDPG"):
        difference, low, high = diff_ci(last[less], last[more])
        print(f"{more} - {less}: {difference:.1f}  [{low:.1f}, {high:.1f}]")
    print(f"{'random actions':20s} {read('hopper_random_seed3000')['return_'].mean():7.1f}")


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


def results_table():
    """The rows of the results table: the three agents and the two differences with their intervals, then a perfect skier
    with each view. A half is rounded up, as by hand."""
    numbers = {row["number"]: row for row in csv.DictReader(open("results/main.csv"))}
    for best in csv.DictReader(open("results/best.csv")):
        s, cells = f"{float(best['spacing']):g}", []
        for name in ("A finished", "B finished", "C finished", "B - A", "C - B"):
            row = numbers[f"{name} at {s} m"]
            mean, low, high = (Decimal(row[k]).quantize(Decimal("0.1"), ROUND_HALF_UP) for k in ("mean", "low", "high"))
            cells.append(f"{mean} [{low}, {high}]")
        cells += [f"{float(best[view]):.0f}" for view in VIEWS]
        print(" & ".join([s, *cells]).replace("-", "$-$"), r"\\")


def learning(stage, view):
    """The percentage of the 20 learning-curve courses finished, as an array [training seed, test, spacing]."""
    runs = [read(f"{stage}_{view}_seed{seed}_curve") for seed in SEEDS[stage]]
    return np.array([100 * run["finished"].reshape(-1, len(SPACINGS)) for run in runs])


def possible(gates, spacing):
    """Whether any steering at all clears the ten gates. linprog looks for a steer between -1 and 1 for every decision
    that puts the skier between the two poles at each gate."""
    passing = round(spacing / STRIDE) * np.arange(1, GATES + 1)         # the number of decisions before each gate
    later = passing[:, None] - np.arange(passing[-1]) - 0.5             # from the middle of each decision to each gate
    moves = GRIP * DT ** 2 * np.clip(later, 0, None)                    # how far one full steer moves the skier by then
    centre, half = np.array(gates[:GATES]).T
    poles = np.concatenate([half + centre, half - centre])
    return optimize.linprog(np.zeros(passing[-1]), np.vstack([moves, -moves]), poles, bounds=(-1, 1)).success


def show(x):
    """The mean of one number for each run, with its interval."""
    low, high = bootstrap_ci(x)
    return f"{np.mean(x):.1f} [{low:.1f}, {high:.1f}]"


def text_numbers():
    """The other numbers that the text of the paper quotes, roughly in its order. Those of the main runs were worked out
    after seeing the main results, so they describe what happened and are not a test."""
    pilot = finished("pilot")
    print("Pilot, B - A at 12 m and at 24 m:", *(pilot["B"] - pilot["A"]).mean(axis=0)[[2, -1]].round(1))
    for view in VIEWS:
        for seed, curve in zip(SEEDS["pilot"], learning("pilot", view)):
            print(f"Pilot, {view} seed {seed}, mean of all spacings at each test:", *curve.mean(axis=1).round().astype(int))
    courses = np.array(unseen_courses("main"))                          # [course, gate, (centre, half-width)]
    print("Courses that nobody can finish at 9 m:", sum(not possible(gates, 9.0) for gates in courses))
    normal, fine = (np.genfromtxt(f"results/{name}.csv", delimiter=",", skip_header=1) for name in ("best", "best_fine"))
    print("Perfect skier, largest change with steps half as large:", np.abs(fine - normal).max().round(1), "points")

    curves = {method: runs.mean(axis=0) for method, runs in hopper_curves().items()}
    behind = curves["TD3"] < curves["DDPG"]
    print("Hopper, tests at which TD3 is behind on average:", sum(behind), "of", len(behind))
    same = [np.array_equal(read(f"hopper_{run}")["return_"], read(f"hopper_full_{run}")["return_"][:600])
            for run in (f"{method}_seed{seed}" for method in ("TD3", "DDPG") for seed in range(5))]
    print("Hopper, runs whose first 60 tests are identical to those of the shorter runs:", sum(same), "of", len(same))
    shorter = [read(f"hopper_DDPG_seed{seed}")["return_"][-100:].mean() for seed in range(5)]               # ten tests
    print("Hopper, DDPG in the shorter runs, mean of the last ten tests:", show(shorter))

    runs = {view: [read(f"main_{view}_seed{seed}_test") for seed in SEEDS["main"]] for view in VIEWS}
    at_12 = {view: np.array([run[run["spacing"] == 12] for run in runs[view]]) for view in VIEWS}       # [seed, course]
    done = {view: 100.0 * (at_12[view]["gates"] == GATES) for view in VIEWS}
    gain, rng = done["B"] - done["A"], np.random.default_rng(0)
    print("B - A at 12 m, lowest and highest of the 20 pairs:", gain.mean(axis=1).min(), gain.mean(axis=1).max())
    print("B at 12 m, the three weakest runs:", *np.sort(done["B"].mean(axis=1))[:3])
    boots = [gain[rng.integers(20, size=20)][:, rng.integers(400, size=400)].mean() for _ in range(10000)]
    print("B - A at 12 m, interval if the 400 courses are resampled too:", *np.percentile(boots, [2.5, 97.5]).round(1))
    for s in (12.0, 13.5):
        print(f"A perfect skier at {s:g} m that passes at least 20 cm inside every pole, with the view of A and of B:",
              *(best(view, s, 0.2).round(1) for view in "AB"))
    print("A perfect skier at 12 m if the gates are 1.5 to 6.8 m to the side, with the view of B:",
          best("B", 12.0, sidestep=(1.5, 6.8)).round(1))
    print("A perfect skier at 12 m if the gates are 0.5 to 7.8 m to the side, with the view of B and of C:",
          *(best(view, 12.0, sidestep=(0.5, 7.8)).round(1) for view in "BC"))

    percent = finished("main")                                          # a row for each run, a column for each spacing
    b, c = percent["B"][:, 0], percent["C"][:, 0]                       # at 9 m
    print(f"At 9 m, the best run of B: {b.max():.1f}, runs of C above it: {sum(c > b.max())},",
          f"runs under 40% of B: {sum(b < 40)}, of C: {sum(c < 40)}")
    for s in (16.5, 22.5, 24):
        c = percent["C"][:, list(SPACINGS).index(s)]
        print(f"C at {s:g} m, the runs under 100%:", *c[c < 100])
    weak = percent["C"][:, -1] < 100                                    # the runs of C under 100% at 24 m
    at_24 = np.array([run[run["spacing"] == 24] for run in runs["C"]])  # [seed, course]
    seed, course = np.nonzero(at_24["gates"] < 2)                       # out at gate 1 or 2, the only ones with a position
    gate = at_24["gates"][seed, course].astype(int)                     # the gate that was missed, counted from 0
    (centre, half), after = courses[course, gate].T, courses[course, gate + 1, 0]
    off = at_24["x_gate2"][seed, course] - centre                       # how far the skier was from the middle of it
    near = np.sign(off) == np.sign(after - centre)                      # missed on the side of the next gate
    print(f"C at 24 m, descents that miss a gate: {np.sum(at_24['gates'] < GATES)}, at gate 1 or 2: {len(off)}, of these",
          f"on the side of the next gate: {near.sum()}, on average {100 * np.mean(abs(off) - half):.1f} cm outside the pole")
    print("A and B at 24 m, the lowest run:", *(percent[view][:, -1].min() for view in "AB"))
    b, c = learning("main", "B"), learning("main", "C")                 # the 20 curve courses: [seed, test, spacing]
    print("C at 24 m on the curve courses, the same runs one test before the last:", *c[weak, -2, -1])
    print("C - B at 9 m on the curve courses, mean of the ten tests:", show((c - b)[:, :, 0].mean(axis=1)))
    for view, spacings in ("A", (12, 13.5)), ("B", (9, 10.5)), ("C", (9, 10.5)):
        for s in spacings:
            curve = learning("main", view)[:, :, list(SPACINGS).index(s)]
            print(f"{view} at {s:g} m on the curve courses, mean at each test:", *curve.mean(axis=0).round(1))

    print("Figure 5, the gate that each run of A misses:", *np.sort(at_12["A"]["gates"][:, 0] + 1).astype(int))
    for view in VIEWS:
        paths = [read(f"main_{view}_seed{seed}_path") for seed in SEEDS["main"]]
        there = np.array([path[64] for path in paths if len(path) > 64])        # gate 8 comes after 64 decisions
        print(f"Figure 5, {len(there)} runs of {view} reach gate 8, on average at x = {there['x'].mean():.1f} m",
              f"with a sideways speed of {there['u'].mean():.1f} m/s")
    print("Courses at 12 m that no run of A finishes:", sum(done["A"].max(axis=0) == 0))
    for gate in (3, 5):
        a, b = (100 * np.mean(at_12[view]["gates"] >= gate, axis=1) for view in "AB")
        print(f"Descents at 12 m that clear gate {gate}: A {show(a)}, B {show(b)}, B - A {show(b - a)}")
    for s in (9, 10.5, 12):
        one = {}                                                        # the percentage cleared of the gates 2 to 10 reached
        for view in "AB":
            gates = np.array([run["gates"][run["spacing"] == s] for run in runs[view]])                 # [seed, course]
            cleared = np.array([np.sum(gates >= gate, axis=1) for gate in range(1, GATES + 1)])         # [gate, seed]
            one[view] = 100 * cleared[1:].sum(axis=0) / cleared[:-1].sum(axis=0)
        print(f"At {s:g} m, gates 2 to 10 cleared of those reached: A {show(one['A'])}, B {show(one['B'])},",
              f"B - A {show(one['B'] - one['A'])}")
    print(f"A at 12 m, descents that miss gate 1 or 2: {100 * np.mean(at_12['A']['gates'] < 2):.1f}%")
    turns = np.sign(np.diff(courses[:, :3, 0]))                         # which way gate 2 lies from gate 1, and 3 from 2
    same = turns[:, 0] == turns[:, 1]
    for view, run in at_12.items():
        towards = turns[:, 1] * run["u_gate2"]                          # sideways speed towards gate 3 on passing gate 2
        for name, kind in ("same direction again", same), ("opposite direction", ~same):
            there, misses = (run["gates"] > 1) & kind, (run["gates"] == 2) & kind       # past gate 2, and out at gate 3
            speed = [towards[seed][there[seed]].mean() for seed in SEEDS["main"]]
            clear = [100 * np.mean(run["gates"][seed][there[seed]] > 2) for seed in SEEDS["main"]]
            print(f"{view} at 12 m, {name}: {show(speed)} m/s towards gate 3 on passing gate 2,",
                  f"{show(clear)}% clear gate 3, and the {misses.sum()} that miss it had {towards[misses].mean():.1f} m/s")
    far = np.abs(courses[:, 2, 0] - courses[:, 1, 0]) > np.mean(SIDESTEP)     # gate 3 is in the far half of its range
    for view in "BC":
        at_9 = np.array([run[run["spacing"] == 9] for run in runs[view]])
        towards = turns[:, 1] * at_9["u_gate2"]
        for name, kind in ("more", far), ("less", ~far):
            speed = [towards[seed][(at_9["gates"][seed] > 1) & kind].mean() for seed in SEEDS["main"]]
            print(f"{view} at 9 m, gate 3 {name} than {np.mean(SIDESTEP):.2f} m to the side:",
                  f"{show(speed)} m/s towards gate 3 on passing gate 2")


if __name__ == "__main__":
    {"hopper": hopper_results, "pilot": check_pilot, "main": main_results, "table": results_table,
     "text": text_numbers}[sys.argv[1]]()
