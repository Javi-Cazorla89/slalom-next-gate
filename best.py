"""How a perfect skier would do with the view of each agent, at each gate spacing. Nothing here is trained.

    python best.py          saves the percentages of courses finished in results/best.csv
    python best.py fine     does the same with steps half as large, in results/best_fine.csv, to see how exact they are

This is value iteration. It works backwards from gate ten: for every position and speed it tries nine steers and keeps the
one with the best chance of finishing. Where the view does not say which gate comes next, the chance is the average over
the gates that could come. The skier moves exactly as in slalom.py. It also knows which gate it is at, which no agent is
told, and remembers the gate spacing, which agents A and B can only see at the start of each gap. The percentages are
right to within about 3 points: finer steps bring them closer, but take much longer."""
import csv
import sys

import numpy as np

from slalom import DT, GATES, GRIP, SIDESTEP, SPACINGS, STRIDE, VIEWS, WIDTH

FULL = 8 if sys.argv[1:] == ["fine"] else 4             # how many steps of speed a full steer adds in one decision
DU = GRIP * DT / FULL                   # one step of speed
DX = DU * DT / 2                        # one step of position: in steps, a decision moves the skier by old plus new speed
U = np.arange(-10 * FULL, 10 * FULL + 1)                # speeds up to 12 m/s, counted in steps
X = np.arange(-175 * FULL, 175 * FULL + 1)              # positions up to 10 m, counted in steps
HALVES = np.linspace(*WIDTH, 7)[1::2] / 2               # half-widths of a gate: the middles of 3 equal parts


def place(values, table):
    """Where these values are in a table of steps. A value off the table counts as its edge."""
    return np.clip(values, table[0], table[-1]) - table[0]


# the row and the column of the skier after one decision, for each steer from full left to full right
AFTER = [(place(X[:, None] + U + (U + k), X), place(U + k, U)) for k in range(-FULL, FULL + 1)]


def leg(chance, half, spacing):
    """The best chance of finishing at the start of a gap, given the chance on passing the gate at its end, which has this
    half-width. Tables have a row for each position (from the centre of that gate), a column for each speed, and a layer
    for each thing that the view can tell about the gate after it."""
    chance = np.where(np.abs(X * DX)[:, None, None] <= half, chance, 0)         # a missed gate ends the descent
    for _ in range(round(spacing / STRIDE)):
        chance = np.max([chance[after] for after in AFTER], axis=0)             # the best of these steers
    return chance


def best(view, spacing, margin=0, sidestep=SIDESTEP):
    """The percentage of courses that a perfect skier with this view finishes. With a margin (in metres), it has to pass at
    least this far inside every pole, as if all gates were narrower. With another sidestep, the gates vary more or less."""
    halves = HALVES - margin
    sides = np.linspace(*sidestep, 35)[1::2]            # sideways distances: the middles of 17 equal parts of their range
    # the gates that could come next, in groups that look the same to the skier
    left = [(-d, half) for d in sides for half in halves]
    right = [(d, half) for d in sides for half in halves]
    told = {"A": [left + right], "B": [left, right], "C": [[gate] for gate in left + right]}[view]
    chance = np.ones((len(X), len(U), len(told)), dtype=np.float32)             # after gate ten the descent is finished
    for _ in range(GATES - 1):
        # the average over what the view may tell in the next gap, which the skier only finds out when that gap starts
        legs = {half: leg(chance, half, spacing).mean(axis=2) for half in halves}
        # the average over the gates in each group, with positions now from the centre of the gate before
        chance = np.stack([np.mean([legs[half][place(X - round(d / DX), X)] for d, half in gates], axis=0)
                           for gates in told], axis=2)
    # gate 1 is straight below the start
    return 100 * np.mean([leg(chance, half, spacing)[place(0, X), place(0, U)] for half in halves])


if __name__ == "__main__":
    with open("results/best_fine.csv" if FULL == 8 else "results/best.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["spacing", *VIEWS])
        for spacing in SPACINGS:
            a, b = best("A", spacing), best("B", spacing)
            # C takes longest, and it sees all that B sees: where B can finish every course, C can too
            c = best("C", spacing) if b < 99.95 else b
            out.writerow([spacing, round(a, 1), round(b, 1), round(c, 1)])
            print(spacing, round(a, 1), round(b, 1), round(c, 1), flush=True)
