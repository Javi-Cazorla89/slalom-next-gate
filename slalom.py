"""The slalom: a skier held at 16 m/s, ten gates, and three agents that see different amounts of the next gate.

Distances are in metres and times in seconds. x is the sideways position and u the sideways speed."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

SPEED = 16.0                            # downhill speed, a constant: the automatic brake is taken as perfect
GRIP = 13.0                             # largest sideways acceleration, m/s^2
STRIDE = 1.5                            # downhill distance between two decisions
DT = STRIDE / SPEED                     # the time between two decisions, about 0.09 s
GATES = 10
SPACINGS = np.arange(9.0, 24.1, STRIDE)         # gate spacings from 9 to 24 m, each a whole number of decisions
SIDESTEP, WIDTH = (2.5, 5.8), (3.6, 4.6)        # sideways distance between gate centres, and width of a gate
VIEWS = {"A": "Reactive", "B": "Direction", "C": "Full preview"}


def course(rng):
    """The gates of one course, as (sideways position of the centre, half-width). Gate 1 is straight below the start.
    Each gate after that is to the left or to the right of the one before, with equal chance. Two spare gates follow
    gate ten: one for the view at gate ten, and one for the view just after it, which TD3 uses too (see step)."""
    centre, gates = 0.0, []
    for i in range(GATES + 2):
        if i > 0:
            centre += rng.choice([-1, 1]) * rng.uniform(*SIDESTEP)
        gates.append((centre, rng.uniform(*WIDTH) / 2))
    return gates


def shortest_gap(u, d):
    """The shortest gap, in metres, in which a skier can move d metres sideways, starting with sideways speed u towards
    the next gate: L_min = (v / a) (sqrt(u^2 + 2ad) - u)."""
    return SPEED / GRIP * (np.sqrt(u ** 2 + 2 * GRIP * d) - u)


class Slalom(gym.Env):
    """One descent of a course. The agent steers every 1.5 m. It earns 1 for each gate it clears, and the descent ends
    at the first gate it misses or after gate ten."""

    def __init__(self, view):
        self.view = view
        self.action_space = spaces.Box(-1.0, 1.0, (1,), np.float32)             # full steer to one side or the other
        self.observation_space = spaces.Box(-np.inf, np.inf, (8,), np.float32)

    def reset(self, seed=None, options=None):
        """Starts a descent on a new random course, or on the course and spacing given in options."""
        super().reset(seed=seed)
        self.gates, self.spacing = options or (course(self.np_random), self.np_random.choice(SPACINGS))
        self.x, self.u = 0.0, 0.0
        self.gate, self.distance = 0, self.spacing      # the current gate, and the downhill distance to it
        return self.see(), {}

    def step(self, action):
        """Steers for 1.5 m. Returns the new view, the reward, whether a gate was missed (terminated), whether gate ten
        was cleared (truncated), and an empty dictionary. Gate ten is a cut, not an end: the agent is not told which
        gate it is at, so TD3 learns as if the slope went on."""
        a = GRIP * float(np.clip(action[0], -1, 1))
        self.x += self.u * DT + a * DT ** 2 / 2         # d = ut + at^2/2
        self.u += a * DT
        self.distance -= STRIDE
        reward, missed = 0.0, False
        if self.distance == 0:
            centre, half = self.gates[self.gate]
            missed = abs(self.x - centre) > half
            if not missed:
                reward, self.gate = 1.0, self.gate + 1
            self.distance = self.spacing
        return self.see(), reward, missed, self.gate == GATES, {}

    def see(self):
        """The 8 numbers that the agent sees: its sideways speed; how far the current gate is to the side and downhill,
        and its half-width; the side of the next gate (B and C); and how far the next gate is to the side of the current
        one and below it, and its half-width (only C). Each is divided by about its largest value. What an agent cannot
        see is 0."""
        centre, half = self.gates[self.gate]
        next_centre, next_half = self.gates[self.gate + 1]
        sidestep = next_centre - centre
        seen = [self.u / 10, (centre - self.x) / 6, self.distance / 24, half / 2.3, 0, 0, 0, 0]
        if self.view in ("B", "C"):
            seen[4] = np.sign(sidestep)
        if self.view == "C":
            seen[5:] = sidestep / 6, self.spacing / 24, next_half / 2.3
        return np.array(seen, dtype=np.float32)
