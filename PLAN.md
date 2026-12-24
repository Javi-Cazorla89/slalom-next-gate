# RL Coursework: How much does a skier need to know about the next turn?

## A note on simplicity

This is probably the most important thing for me going into this project. I don't want this to become another monster.

- **Research.** One clear research question, one main experiment and a predefined analysis. If a result is inconclusive, explain why and leave it at that.
- **Code.** Follow the style of the coursework labs, reuse existing functions and keep the number of scripts small. I should be able to explain every line.
- **Writing.** Straightforward British English, in my own tone. Avoid unnecessary complexity, repetition and overly formal academic language.
- **AI log.** Extremely brief. One short line per session recording the date, tool, version, model and assistance provided. No lengthy summaries.
- **My involvement.** I want to understand the physics, algorithm, experimental design and results properly and be comfortable defending the decisions I've made.

Before adding anything, ask whether it actually helps answer the research question.

## 1. The idea

Imagine skiing down a slope. If the gates are sufficiently far apart, I should be able to pass through one gate, look for the next one and make the turn in time.

As the gates get closer together, there comes a point where I need to start preparing for the next turn before I've even passed the current gate.

But how much do I actually need to know? Is knowing whether the next gate is on my left or right enough? Or do I need to know exactly where it is?

**How much does a skier need to know about the next gate, and how does this depend on the distance between gates?**

## 2. Motivation and existing research

There are three areas of research I'm particularly interested in.

### Anticipation in skiing

Decroix et al. (2017) investigated the visual behaviour of expert and non-expert slalom skiers. They found that experts focused more on the second upcoming pole.

Reid et al. (2020) investigated the mechanics of slalom skiing and found that skiers were already orientating their skis towards the upcoming turn while completing the previous one.

Both papers suggest that anticipation plays an important role in skiing.

### How much visual information do we need?

Jansen and Fajen (2024) investigated how restricting the distance at which upcoming gates became visible affected participants flying a simulated drone. Reduced visibility resulted in longer trajectories and slower, more variable speeds.

In a subsequent study, Jansen and Fajen (2025) found that participants adapted their approach to the current gate depending on the angle and distance of the following gate. This was particularly apparent when controlling a less agile drone.

What I find interesting is that the authors explicitly considered whether participants could be responding simply to the direction of the next gate. Although participants used more detailed information when it was available, the researchers didn't directly investigate whether direction alone would have been sufficient.

### Anticipation in reinforcement learning

Song et al. (2021) trained RL agents to race drones through a series of gates. In their ablation study, increasing the number of observable gates from one to two reduced the crash rate from 23% to 2.5% on tracks with displaced gates. Adding a third gate provided relatively little additional benefit.

## 3. My contribution

Previous research has investigated how far ahead people look, how they use information about upcoming turns and how many gates an RL agent benefits from observing.

What I'd like to investigate is how much information about the next gate is actually necessary.

If I give an agent a single bit of information indicating whether the next gate is on the left or right, how much of the benefit of seeing the entire gate can I achieve?

I'd also like to investigate how this changes as the physical difficulty of making the turn increases.

## 4. The physics

Before training anything, I'd like to approach this as a simple mechanics problem.

Assuming a constant downhill velocity, the time available to reach the next gate is

$$t=\frac{L}{v}$$

The maximum sideways displacement can be approximated using

$$d=ut+\frac{1}{2}at^2$$

Rearranging gives an estimate of the minimum downhill distance required to reach the next gate.

$$\boxed{L_{\min}=\frac{v}{a}\left(\sqrt{u^2+2ad}-u\right)}$$

Where $v$ is the downhill velocity, $u$ is the sideways velocity towards the next gate, $a$ is the maximum available sideways acceleration and $d$ is the required sideways displacement.

For example, assuming a downhill velocity of 16 m/s, maximum sideways acceleration of 13 m/s² and a required sideways displacement of 3 m, the theoretical predictions are approximately:

| Sideways velocity | Minimum distance required |
| --- | --- |
| 3 m/s towards the next gate | 7.8 m |
| Travelling straight | 10.9 m |
| 3 m/s away from the next gate | 15.2 m |

The same 12-metre gap could therefore be achievable or impossible depending on how I leave the previous gate.

This gives me a physical explanation for why anticipation might be useful. I'd use this simplified model to motivate my hypothesis and help interpret the results.

## 5. Hypothesis

I'd expect three things to happen.

- At larger gate spacings, looking ahead provides relatively little benefit.
- As the gates get closer together, knowing the direction of the next turn becomes increasingly useful.
- At particularly short spacings, knowing the exact geometry of the next gate may provide an additional benefit.

Eventually, the gates may become so close together that all three agents struggle regardless of how much information they receive.

## 6. The agents

I'd use TD3 to train three agents in a simulated ten-gate slalom.

| Agent | Information available |
| --- | --- |
| A: Reactive | Position and width of the current gate. |
| B: Direction | Everything A knows, plus whether the next gate is on the left or right. |
| C: Full preview | Everything B knows, plus the exact position and width of the next gate. |

All three agents would have access to the same information about their own movement, with identical training settings and budgets.

I'd use a shared automatic brake during evaluation to prevent agents compensating for limited information simply by slowing down.

## 7. Experimental design

### Reproduction

Reproduce the comparison between TD3 and DDPG on Hopper from Fujimoto et al. (2018), Figure 5(b).

I'd also read the original DDPG paper by Lillicrap et al. (2015) to understand the problems TD3 was developed to address.

I'd reuse my existing Hopper runs as a scaled reproduction.

### Pilot study

Run three separate training seeds per agent to check that the environment behaves correctly, all three agents learn reliably and the training budget is appropriate.

Finalise the experimental design before running the main experiment.

### Main experiment

| Setting | Proposed value |
| --- | --- |
| Algorithm | TD3 |
| Agents | 3 |
| Training seeds per agent | 20 |
| Training steps | 1,024,000 |
| Training gate spacings | 12–24 m |
| Evaluation gate spacings | 12, 15, 18, 21 and 24 m |
| Target speed | 16 m/s |
| Unseen courses per spacing | 400 |
| Total new training runs, including pilot | 69 |

I'd train on the same range of course conditions used during evaluation and test every agent on matched unseen courses, keeping the sequence of turns, sideways displacements and gate widths consistent across comparisons.

## 8. Analysis

The main performance measure would be the percentage of courses successfully completed.

There are two comparisons I'm interested in.

- **B vs A.** How much does knowing the direction help, and how does this change with gate spacing?
- **C vs B.** How much additional benefit does knowing the exact geometry provide?

The first would be my primary comparison. I'd directly test how the advantage of direction changes between the shortest and longest spacings.

I'd report paired differences, individual training seeds and 95% bootstrap confidence intervals, following the approach used in the labs.

I'd also use the recorded trajectories to investigate whether agents with advance information leave the current gate in a better position to reach the next one, relating this back to the physics.

## 9. Figures

I'd aim for five figures.

1. The simulator and the three observation spaces.
2. The physics behind anticipating a turn.
3. TD3 and DDPG learning curves on Hopper.
4. Course completion against gate spacing for all three agents.
5. Example trajectories illustrating how the agents approach the same turn.

The fourth figure should communicate the main findings of the entire project.

## 10. Previous work and scope

I'd acknowledge the previous skiing experiments and explain how their findings and limitations motivated this study. I'd keep the new training runs and analysis separate.

No PPO, unreliable cues, additional algorithms, extensive hyperparameter searches or unnecessary follow-up experiments.

I'd keep v12 untouched as a backup and aim to have the new results by 3 January, leaving the remaining time before the 11 January deadline for writing, checking and submission.

Ultimately, I want to approach the same problem from both an engineering and a reinforcement learning perspective.

I can use relatively simple mechanics to make a prediction, then investigate whether an RL agent learns behaviour consistent with that prediction.

I'm happy for the hypothesis to be wrong. As long as I've designed a good experiment and can explain what happened, I think that makes for an interesting paper.

## 11. Decisions made after the plan

Everything above is the original plan, unchanged. The decisions below were made on 23 December 2026, before any pilot run. Claude Code suggested them. I chose the first two from the options it gave me.

**Changes to the plan**

- **Gate spacings run from 9 to 24 m, every 1.5 m**, in training and in testing. From 12 m up, the best possible skier who knows only the side already finishes every course, so 12–24 m couldn't test the third expectation in section 5. The primary comparison is still 12 m against 24 m.
- **The brake holds 16 m/s in training too**, so the simulator matches the formula in section 4.

**Details of the simulator**

- The skier steers once every 1.5 m, so every gate falls exactly on a decision.
- Gate 1 is straight below the start. Otherwise about one course in ten at 12 m is impossible for anyone.
- Gates are 3.6–4.6 m wide and 2.5–5.8 m to the side of the last one, as in my earlier project.
- A gate cleared earns 1. The descent ends at the first gate missed.

**Pilot rule.** The pilot passes if the code tests pass and at least two of the three runs of every agent finish 90% of the courses at 24 m. If it fails, only the number of training steps changes, for all three agents. Pilot runs are never used to compare the agents.

**Analysis**

- Primary comparison: first B − A at 12 m, then whether B − A is larger at 12 m than at 24 m. Both use the 20 paired differences and a 95% bootstrap interval.
- Everything else, including C − B, describes the results and isn't a test.
- Every run counts. A run that finishes under half of the 24 m courses is called failed and still counts. A run is only repeated if the software crashes, with the same seed.
- Leaving a gate well placed means that gate 3 is still within reach on passing gate 2, by the formula in section 4. This is measured at 12 m.

## 12. After the pilot

Added on 23 December 2026, after the nine pilot runs and before any main run. Claude Code suggested the points below.

**The pilot passed.** The code tests pass. At 24 m, A finished 100, 100 and 100% of the courses, B 100, 100 and 100%, and C 68, 100 and 100%. In that weaker run, C heads for the next gate too early when two left turns follow each other, and passes the wrong side of the pole by about 10 cm.

**The training stays the same.** From about 300,000 steps the learning curves are level for all three agents, so 1,024,000 steps are enough.

**What section 11 left open**

- The hypothesis is supported if both intervals of the primary comparison are wholly above zero, and wrong if either is wholly below zero. Otherwise the result is inconclusive.
- A skier who misses gate 1 or gate 2 doesn't count as well placed. The first version of the analysis missed the gate 2 case. The distance d in the formula runs to the nearer edge of gate 3.
- At 9 m, 30 of the 400 main courses can't be finished by anyone, so 92.5% is the most any agent can reach there.
- Clearing gate ten ends the descent, but TD3 learns as if the slope went on, because the agents aren't told which gate they are at.
- Only C is told the gate spacing, as part of the exact position. A and B can partly work it out from their own movement.

**Added on 23 December 2026 while the main runs were training, before any of their results were looked at**

- Figure 4 also shows, as circles, how a perfect skier would do with each agent's view (left) and the differences between those numbers (right). `best.py` works this out backwards from gate ten, without any training. Finer checks put its numbers within about 3 points of the exact ones.

**Added on 24 December 2026**

- I decided to run the Hopper comparison again for this project instead of reusing my runs of 13 December. The settings and the training seeds are the same, and so are the results.
- I decided to run the Hopper comparison at the full scale of the paper, with 1,000,000 steps and ten training seeds instead of 300,000 steps and five seeds. Claude Code suggested this after the review of the paper, and the other two points below. All three were set before these runs started.
- The measure is the mean return over the last ten tests, as in Table 2 of Fujimoto et al. (2018). There, TD3 reaches 3,305 and their own DDPG (the row called AHE) 1,062. I compare my TD3 and DDPG with a 95% bootstrap interval, without pairing the runs, as two runs with the same seed only start the same way.
- In my shorter runs, DDPG scored about twice as much as in the paper. The code that the authors released makes all its updates at the end of each episode, while the library makes one after every step. Ten more runs of DDPG with their way of updating (DDPG_episode) test if this explains the difference.
