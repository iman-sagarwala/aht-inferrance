# Comparing LBF policies

All four boards default to a 20x20 grid with four agents, 30 fruits and no obstacles.
On the standard board the same seeds retain their former robot and fruit positions.
The previous 25 block locations are open for movement.
Saved runs, saved setup overrides and the separate Forager demo retain their own settings.

Open the simulator or setup page and use the first board selector to choose
GRILL or Original Oracle. The other runs on board three. Board two runs GRILL-M.
Board four runs Forager. Each agent sees three cells along each axis, including
diagonals, and plans shortest paths only within this area. It counts visible
strength. Each robot tries the nearest reachable unfamiliar fruit type first.
For familiar types, it divides learned mean points by walking time plus
one loading step. It replans every step. After five failed loads it skips
that fruit for five steps. Without a candidate it walks straight until blocked
and turns 90 degrees. Memory resets per run. The demo shows step 51.

A fruit is collected in one step when the summed ability of robots loading
from its four adjacent cells meets or exceeds its level. Failed attempts
do not accumulate. The reward is paid once.

Each board controls all its agents with one policy. Play, Step and the slider
share a clock. A board that finishes early stays on its final frame.
Save full run stores all four trajectories locally. Pre-comparison recordings
still replay as a single board.

## Fixed rewards

Each collected apple earns 1, orange 2, pear 3, mango 4 and plum 6 points.
White fruit numbers show required strength. Fruit level is sampled independently of type. Both
Oracles rank feasible targets by points. The learned networks observe type
and level, never the lookup table. Replays saved before this change keep
their original level-based scores.

## Python and browser parity

Run `python scripts/lbf_sim.py` from the repository root. The local page and
GitHub Pages run the browser engine. The local Python endpoint
`/api/compare?grid=20&agents=4&fruits=30&types=5&obst=0&steps=100&seed=0&policy=grill`
independently runs the comparison using JAX. Use `levels=2,1,3,4` for explicit
setup levels. For one policy use `/api/episode` with grill, grillm, forager, oracle or
baseline. The first call for a shape can take time to compile.

Both engines use Mulberry32 for board generation and sampled decisions.
They block movement into occupied starting cells, obstacles and unconsumed
fruits. Lowest agent index wins ties for an empty cell. Only orthogonal
LOAD actions contribute to collection. Each collected fruit reward is credited once
to the team. The standalone A* Oracle assumes all agents can help, regardless of distance. Ties use A* from the rounded team midpoint, ignoring temporary agent occupancy. The midpoint is a virtual origin even on a blocked cell. Agents skip targets they cannot reach and walk from their own positions around other agents. Coordination and progress are not guaranteed. The original
training interface retains scalar learner actions and individual rewards.
Use the comparison runner for matched seeds, obstacles and team scoring.
JAX and JS numerical precision differs, so draws near a probability boundary
can occasionally diverge.

## Experimental learned policies

New comparisons run for exactly 100 steps. Existing recordings keep their original length.
Running `python scripts/train_comparison.py`
trains without blocks for 100 steps per board (153,600 environment steps per model) and replaces docs/weights.js.
The simulator uses local GRILL and GRILL-M adaptations. The original NEW5
and NEW6 classes retain their fixed goal heads for legacy experiments.
The comparison trainer implements shared-policy PPO in a separate loop.
Each saved policy trained on seeds 100000 through 101535 with 12 boards per batch,
128 batches and 100 steps per board. This gives 153,600 environment steps
and 614,400 agent decisions per model. GRILL uses seed 42 and GRILL-M
uses 43. Both use the same board generator as Python playback, 20x20 grids,
zero blocks, 30 fruits, five types, levels 1-4 for agents and fruit levels
between 1 and the smaller of 7 and total team ability. Rewards are shared.
All four agents sample independently from the same policy before a joint step.

The goal actor scores each uncollected fruit with the same network. Each
candidate includes its relative offset, distance, type and strength gap,
plus nearest teammate distance and joint ability features. The actor also
sees average fruit features, own and nearest teammate state and mean teammate
state. An idle candidate is always available. GRILL-M adds a separate LSTM
state per robot, trained to predict its nearest teammate's action. The
shared movement controller imitates greedy movement from synthetic offsets
up to 19 cells (seed 12, 1,500 updates). It cannot directly see obstacles.
These architectural changes matter when comparing results with the paper.

## Checks

Run `node tests/lbf_goals.cjs`, `node tests/lbf_forager.cjs`, `node tests/lbf_oracle.test.js` and `python tests/compare_simulators.py`.
The latter requires Node and the repository Python dependencies. It compares
all agents' actions, positions, fruit consumption and cumulative rewards
at every timestep across four seeded boards and four policies.
Run `node tests/lbf_scores.cjs` to check every frame and print mean points for seeds 0-49 on matched open and 25-block boards with a 100-step limit. Add `--small` to evaluate on 8x8 boards.

## Obstacle-free evaluation

[Per-seed team scores](tests/open100_scores.csv) cover seeds 0 through 49, with the
same 100-step horizon and identical initial fruit and robot positions for each
policy. Run `node tests/lbf_scores.cjs --csv` to print current open-board scores.
The previous columns use the earlier local 50-step, 25-block training run
evaluated on those same open boards. Both training horizon and block count changed.

| Policy | Previous mean | Current mean |
| --- | ---: | ---: |
| GRILL | 47.44 | 47.76 |
| GRILL-M | 47.18 | 47.32 |
| Forager | 50.94 | 50.94 |
| Original Oracle | 23.82 | 23.82 |

GRILL improved on 26 seeds and declined on 21. GRILL-M improved on 24 and
declined on 22. The small average changes are inconclusive with one training
run per model. Forager and Oracle were unchanged on every seed.
