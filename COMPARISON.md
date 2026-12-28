# Comparing LBF policies

Open the simulator or setup page and use the first board selector to choose
GRILL or Original Oracle. Boards two and three run GRILL-M and Oracle A*.
Board four uses the same GRILL-M encoder, goal weights and sampling as board two.
Each robot uses A* to reach a free loading cell beside its sampled fruit.
A blocked path causes a wait for one step. The next decision uses the actual
previous action, so subsequent goals can diverge as the boards evolve.
Each board controls all its agents with one policy. Play, Step and the slider
share a clock. A board that finishes early stays on its final frame.
Save full run stores all four trajectories locally. Pre-comparison recordings
still replay as a single board.

## Fixed rewards

Each collected apple earns 2, orange 4, pear 6, mango 10 and plum 5 points.
White numbers are required strength, sampled independently of type. Both
Oracles rank feasible targets by points. The learned networks observe type
and level, never the lookup table. Replays saved before this change keep
their original level-based scores.

## Python and browser parity

Run `python scripts/lbf_sim.py` from the repository root. The local page and
GitHub Pages run the browser engine. The local Python endpoint
`/api/compare?grid=8&agents=2&fruits=5&types=3&obst=6&steps=30&seed=0&policy=grill`
independently runs the comparison using JAX. Use `levels=2,1` for explicit
setup levels. For one policy use `/api/episode` with grill, grillm, grillm_astar, oracle or
baseline. The first call for a shape can take time to compile.

Both engines use Mulberry32 for board generation and sampled decisions.
They block movement into occupied starting cells, obstacles and unconsumed
fruits. Lowest agent index wins ties for an empty cell. Only orthogonal
LOAD actions contribute to collection. Each collected fruit reward is credited once
to the team. The A* Oracle assumes all agents can help, regardless of distance. Ties use A* from the rounded team midpoint, ignoring temporary agent occupancy. The midpoint is a virtual origin even on a blocked cell. Agents skip targets they cannot reach and walk from their own positions around other agents. Coordination and progress are not guaranteed. The original
training interface retains scalar learner actions and individual rewards.
Use the comparison runner for matched seeds, obstacles and team scoring.
JAX and JS numerical precision differs, so draws near a probability boundary
can occasionally diverge.

## Experimental learned policies

Run `python scripts/train_comparison.py` to regenerate docs/weights.js.
The included weights are local trials, not published paper checkpoints.
The repository NEW5 and NEW6 goal actors were trained for 64 iterations of
16 environments x 64 steps (65,536 steps each, seed 42). NEW6 also learns
a recurrent teammate-action representation. Both use a shared small
goal-conditioned controller trained by imitation on synthetic relative offsets
(seed 12, 500 updates). During training the partner pursues the closest fruit.
Training used two agents, five fruit slots, five types, shared collection rewards, no preference features,
and an obstacle-free 8x8 grid. The controller sees relative displacement,
not walls. Evaluation uses the sampled goal with consumed and absent slots
masked and the modal low-level action. Hidden state is separate per agent.
For larger boards the learned policies use the nearest teammate and up to
five nearest remaining fruits. All five types have separate input bits.
These adaptations and unequal access to obstacle information matter for
research comparisons. Do not interpret trial scores as a replication.

## Checks

Run `node tests/lbf_oracle.test.js` and `python tests/compare_simulators.py`.
The latter requires Node and the repository Python dependencies. It compares
all agents' actions, positions, fruit consumption and cumulative rewards
at every timestep across three seeded boards and five policies.
Run `node tests/lbf_scores.cjs` to check every frame and print mean points for seeds 0-49 on 8x8 boards with two agents, five fruits, six obstacles and a 30-step limit.
