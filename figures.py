"""Draws the figures of the paper from the raw results.

    python figures.py

_style, _save and bootstrap_ci are the functions of Lab 8."""
import matplotlib.pyplot as plt
import numpy as np

from analysis import PUBLISHED, SEEDS, bootstrap_ci, finished, hopper_curves, learning, read
from slalom import GATES, GRIP, SPACINGS, SPEED, VIEWS, shortest_gap
from train import TEST_EVERY, unseen_courses

COLOURS = {"A": "#7B4FA3", "B": "#009E73", "C": "#C27C00", "TD3": "#D55E00", "DDPG": "#0072B2",
           "DDPG_episode": "#8a8a8a"}
LINES = {"A": "-", "B": "--", "C": ":", "TD3": "-", "DDPG": "--", "DDPG_episode": ":"}   # not by the colour alone
GREY = "#8a8a8a"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42})


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, name):
    fig.savefig(f"figures/{name}.pdf", bbox_inches="tight")
    fig.savefig(f"figures/{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def draw_gate(ax, gate, y, **line):
    """A gate as a horizontal opening between two poles, y metres down the slope."""
    centre, half = gate
    ax.plot([centre - half, centre + half], [y, y], marker="o", markersize=4, **line)


def figure_views():
    """Figure 1: the same approach as each of the three agents sees it. Drawn from the first unseen course."""
    one, two = unseen_courses("main")[0][:2]
    gap, side = 12.0, np.sign(two[0] - one[0])
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 3.1), sharex=True, sharey=True)
    for ax, (view, name) in zip(axes, VIEWS.items()):
        ax.plot(0, 0, marker="v", color="black", markersize=7)
        ax.text(0.7, 0, "skier", va="center")
        draw_gate(ax, one, gap, color=COLOURS[view], linewidth=2)
        ax.text(one[1] + 0.5, gap, "gate 1", va="center")
        ax.set_title(f"{view}: {name}")
        if view == "C":
            draw_gate(ax, two, 2 * gap, color=COLOURS[view], linewidth=2)
            ax.text(two[0] + two[1] + 0.5, 2 * gap, f"gate 2\n{gap:.0f} m below,\n{2 * two[1]:.1f} m wide", va="center")
            ax.annotate("", (two[0], 1.5 * gap), (0, 1.5 * gap),
                        arrowprops={"arrowstyle": "->", "color": COLOURS[view], "shrinkA": 0, "shrinkB": 0})
            ax.text(two[0] / 2, 1.5 * gap - 0.8, f"{abs(two[0]):.1f} m", ha="center")
        else:
            draw_gate(ax, two, 2 * gap, color="#c9c9c9", linewidth=1.2, linestyle=":")
            ax.text(two[0], 2 * gap + 1.6, "gate 2, not seen", ha="center", color=GREY)
        if view == "B":
            ax.annotate("", (side * 3, 1.5 * gap), (0, 1.5 * gap), arrowprops={"arrowstyle": "->", "color": COLOURS[view], "linewidth": 2})
            ax.text(side * 1.5, 1.5 * gap - 0.8, "left" if side < 0 else "right", ha="center")
        ax.set_xlabel("Sideways (m)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Downhill (m)")
    axes[0].set_ylim(28, -1.5)
    axes[0].set_xlim(-9, 9)
    _save(fig, "fig1_views")


def figure_physics(d=3.0):
    """Figure 2: the tightest path to a gate edge 3 m away, for three sideways speeds on leaving the previous gate."""
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for u, name, line, spot in ((3, "3 m/s towards\nthe next gate", "-", (3.4, 2.15)), (0, "straight", "--", (7.3, 0.72)),
                                (-3, "3 m/s away from\nthe next gate", ":", (4.6, -0.78))):
        need = float(shortest_gap(u, d))
        t = np.linspace(0, need / SPEED, 60)
        ax.plot(SPEED * t, u * t + GRIP * t ** 2 / 2, line, color="black", linewidth=1.6)
        ax.plot(need, d, "o", color="black", markersize=5)
        ax.text(need + 0.9, d + 0.2, f"{need:.1f} m", ha="right")
        ax.text(*spot, name, fontsize=7, ha="center", va="center")
    ax.axhline(d, color=GREY, linewidth=1, zorder=0)
    for gap in (9, 12):
        ax.axvline(gap, color=GREY, linewidth=1, linestyle="--", zorder=0)
        ax.text(gap + 0.2, -0.78, f"{gap} m gap", color="#555555", fontsize=7, va="center")
    ax.text(0.2, d - 0.1, "edge of the next gate", color="#555555", fontsize=7, va="top")
    ax.set_xlabel("Downhill distance from the previous gate (m)")
    ax.set_ylabel("Sideways distance towards the next gate (m)")
    ax.set_xlim(0, 17)
    ax.set_ylim(-1.2, 3.9)
    ax.set_xticks(range(0, 17, 4))
    ax.spines[["top", "right"]].set_visible(False)
    _save(fig, "fig2_physics")


def figure_hopper():
    """Figure 3: the mean test return of TD3 and DDPG on Hopper, averaged over ten tests at a time, with a 95% bootstrap
    interval over ten seeds. The last point is the measure of Table 2 of Fujimoto et al. (2018), shown as a circle."""
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    for method, c in hopper_curves().items():
        c = c.reshape(len(c), -1, 10).mean(axis=2)
        steps = 50 * np.arange(1, c.shape[1] + 1)
        low, high = zip(*[bootstrap_ci(c[:, j]) for j in range(c.shape[1])])
        ax.fill_between(steps, low, high, color=COLOURS[method], alpha=0.2, linewidth=0)
        ax.plot(steps, c.mean(axis=0), LINES[method], color=COLOURS[method], linewidth=1.6,
                label=method.replace("_episode", ", updates by episode"))
        if method in PUBLISHED:
            ax.plot(1000, PUBLISHED[method], "o", markerfacecolor="none", markeredgecolor=COLOURS[method], markersize=5,
                    clip_on=False)
    ax.plot([], [], "o", markerfacecolor="none", markeredgecolor="black", markersize=5, label="published")
    ax.set_xlabel("Training steps (thousands)")
    ax.set_ylabel("Mean return")
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, None)
    _style(ax)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, -0.03), labelspacing=0.3)
    _save(fig, "fig3_hopper")


def draw_runs(ax, percent, perfect, view, shift, label):
    """One line of Figure 4: the mean over the runs at each spacing, its 95% bootstrap interval, a dot for each run, and
    a circle for a perfect skier (from best.py)."""
    low, high = zip(*[bootstrap_ci(percent[:, j]) for j in range(len(SPACINGS))])
    ax.fill_between(SPACINGS, low, high, color=COLOURS[view], alpha=0.2, linewidth=0)
    ax.plot(SPACINGS, percent.mean(axis=0), LINES[view], color=COLOURS[view], linewidth=1.8, label=label)
    for run in percent:
        ax.plot(SPACINGS + shift, run, "o", color=COLOURS[view], markersize=2.2, alpha=0.4, markeredgewidth=0)
    ax.plot(SPACINGS + shift, perfect, "o", markerfacecolor="none", markeredgecolor=COLOURS[view], markersize=5,
            markeredgewidth=0.9)


def figure_completion():
    """Figure 4, the main result: the courses finished by each agent at each gate spacing, and what the two extra pieces
    of information add. On the right, a line above its circle means that the agent with less information also fell
    further short of a perfect skier."""
    percent, perfect = finished("main"), np.genfromtxt("results/best.csv", delimiter=",", names=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.0, 2.8))
    for shift, (view, name) in zip((-0.2, 0, 0.2), VIEWS.items()):
        draw_runs(left, percent[view], perfect[view], view, shift, f"{view}: {name}")
    draw_runs(right, percent["B"] - percent["A"], perfect["B"] - perfect["A"], "B", -0.15, "B \u2212 A: knowing the direction")
    draw_runs(right, percent["C"] - percent["B"], perfect["C"] - perfect["B"], "C", 0.15, "C \u2212 B: knowing the exact position")
    right.axhline(0, color=GREY, linewidth=1, zorder=1)
    left.set_ylabel("Courses finished (%)")
    right.set_ylabel("Gain (percentage points)")
    for ax in (left, right):
        ax.plot([], [], "o", markerfacecolor="none", markeredgecolor="black", markersize=5, label="perfect skier")
        ax.set_xlabel("Gate spacing (m)")
        ax.set_xticks(SPACINGS[::2])
        ax.legend(frameon=False)
        _style(ax)
    fig.tight_layout()
    _save(fig, "fig4_completion")


def figure_paths(spacing=12.0):
    """Figure 5: all 20 agents of each kind on the first unseen course at 12 m. A red cross marks a missed gate."""
    gates = unseen_courses("main")[0][:GATES]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 4.2), sharex=True, sharey=True)
    for ax, (view, name) in zip(axes, VIEWS.items()):
        for i, gate in enumerate(gates):
            draw_gate(ax, gate, spacing * (i + 1), color="black", linewidth=1.5)
        for seed in SEEDS["main"]:
            path = read(f"main_{view}_seed{seed}_path")
            x, y = path["x"], SPEED * path["time"]
            ax.plot(x, y, color=COLOURS[view], linewidth=0.8, alpha=0.6)
            centre, half = gates[round(y[-1] / spacing) - 1]            # the last gate that it came to
            if abs(x[-1] - centre) > half:
                ax.plot(x[-1], y[-1], "x", color="#B00020", markersize=5, zorder=4)
        ax.set_title(f"{view}: {name}")
        ax.set_xlabel("Sideways (m)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Downhill (m)")
    axes[0].set_ylim(spacing * (GATES + 0.4), 0)
    _save(fig, "fig5_paths")


def figure_learning():
    """Figure 6: the courses finished during training at four gate spacings, on the 20 courses of these tests, with a 95%
    bootstrap interval over the 20 runs."""
    fig, axes = plt.subplots(1, 4, figsize=(3.5, 1.65), sharex=True, sharey=True)
    for ax, spacing in zip(axes, (9, 10.5, 12, 24)):
        for view, name in VIEWS.items():
            c = learning("main", view)[:, :, list(SPACINGS).index(spacing)]         # [training seed, test]
            steps = TEST_EVERY / 1e6 * np.arange(1, c.shape[1] + 1)
            low, high = zip(*[bootstrap_ci(c[:, j]) for j in range(c.shape[1])])
            ax.fill_between(steps, low, high, color=COLOURS[view], alpha=0.2, linewidth=0)
            ax.plot(steps, c.mean(axis=0), LINES[view], color=COLOURS[view], linewidth=1.6, label=f"{view}: {name}")
        ax.set_title(f"{spacing} m")
        ax.set_xlim(0, 1.06)
        ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"])
        _style(ax)
    axes[0].set_ylabel("Courses finished (%)")
    fig.supxlabel("Training steps (millions)", fontsize=8, y=-0.11)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.12),
               columnspacing=1)
    _save(fig, "fig6_learning")


if __name__ == "__main__":
    figure_views()
    figure_physics()
    figure_hopper()
    figure_completion()
    figure_paths()
    figure_learning()
