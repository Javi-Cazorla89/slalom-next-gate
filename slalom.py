"""The slalom: a skier held at 16 m/s, ten gates, and three agents that see different amounts of the next gate.

Distances are in metres and times in seconds. x is the sideways position and u the sideways speed."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

SPEED = 16.0                            # downhill speed, held by the automatic brake
GRIP = 13.0                             # largest sideways acceleration, m/s^2
STRIDE = 1.5                            # downhill distance between two decisions
DT = STRIDE / SPEED                     # the time between two decisions, about 0.09 s
GATES = 10
SPACINGS = np.arange(12.0, 24.1, STRIDE)        # training spacings, each a whole number of decisions
SIDESTEP, WIDTH = (2.5, 5.8), (3.6, 4.6)        # sideways distance between gate centres, and width of a gate
VIEWS = {"A": "Reactive", "B": "Direction", "C": "Full preview"}


def course(rng):
    """The gates of one course, as (sideways position of the centre, half-width). Gate 1 is straight below the start.
    Each gate after that is to the left or to the right of the one before, with equal chance. Two spare gates follow
    gate ten, so that a skier at gate ten sees the same kind of view as at any other gate."""
    centre, gates = 0.0, []
    for i in range(GATES + 2):
        if i > 0:
            centre += rng.choice([-1, 1]) * rng.uniform(*SIDESTEP)
        gates.append((centre, rng.uniform(*WIDTH) / 2))
    return gates


def shortest_gap(u, d):
    """The shortest gap, in metres, in which a skier can move d metres sideways, starting with sideways speed u towards
    the next gate: L_min = (v / a) (sqrt(u^2 + 2ad) - u)."""
    return SPEED / GRIP * (np.sqrt(u ** 2 + 2 * GRIP * np.maximum(d, 0)) - u)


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
        self.gate, self.left = 0, self.spacing          # the current gate, and the distance left to it
        return self.see(), {}

    def step(self, action):
        """Steers for 1.5 m. Returns the new view, the reward, whether a gate was missed, whether gate ten was cleared,
        and an empty dictionary."""
        a = GRIP * float(np.clip(action[0], -1, 1))
        self.x += self.u * DT + a * DT ** 2 / 2         # d = ut + at^2/2
        self.u += a * DT
        self.left -= STRIDE
        reward, missed = 0.0, False
        if self.left == 0:
            centre, half = self.gates[self.gate]
            missed = abs(self.x - centre) > half
            reward = 0.0 if missed else 1.0
            self.gate += 1
            self.left = self.spacing
        return self.see(), reward, missed, self.gate == GATES and not missed, {}

    def see(self):
        """The 8 numbers that the agent sees, divided by fixed sizes so that they stay near the range -1 to 1. What an
        agent cannot see is 0."""
        centre, half = self.gates[self.gate]
        next_centre, next_half = self.gates[self.gate + 1]
        sidestep = next_centre - centre
        seen = [self.u / 10, (centre - self.x) / 6, self.left / 24, half / 2.3, 0, 0, 0, 0]
        if self.view in ("B", "C"):
            seen[4] = np.sign(sidestep)
        if self.view == "C":
            seen[5:] = sidestep / 6, self.spacing / 24, next_half / 2.3
        return np.array(seen, dtype=np.float32)
