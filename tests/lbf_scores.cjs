const assert = require("node:assert/strict");
const fs = require("node:fs");
const code = ["weights", "trial", "oracle"]
  .map(name => fs.readFileSync("docs/" + name + ".js", "utf8")).join("\n");
const sim = eval(code + ";LBF");
const totals = {grill: 0, grillm: 0, grillm_astar: 0, baseline: 0, oracle: 0};
const seeds = 50;
for (let seed = 0; seed < seeds; seed++) {
  let board, initialGoals;
  for (const policy of Object.keys(totals)) {
    const {frames, steps, policy: selected, ...init} = sim.makeEpisode({
      N: 8, nA: 2, nF: 5, T: 5, nO: 6, steps: 30, seed, policy
    }).episode;
    assert.equal(selected, policy);
    // Same observation, memory and random draw must yield the same goal.
    const goals = frames[0].decisions.map(d=>d.target);
    if (policy==="grillm") initialGoals=goals;
    if (policy==="grillm_astar") assert.deepEqual(goals,initialGoals);
    const scenario = [init, frames[0].locs];
    board ??= scenario;
    assert.deepEqual(board, scenario);
    for (const frame of frames) {
      const points = init.fruit_types.reduce((sum, type, i) =>
        sum + (frame.consumed[i] ? [2, 4, 6, 10, 5][type] : 0), 0);
      assert.equal(frame.ret, points);
    }
    totals[policy] += frames.at(-1).ret;
  }
}
for (const [policy, total] of Object.entries(totals)) {
  console.log(policy, total / seeds);
}

// Force the first slot to verify routing independently of goal probabilities.
const scene = {N:6, policy:"grillm_astar", locs:[[2,0],[5,5]], levels:[1,1],
  blocks:[[2,1]], fLocs:[[2,3]], fLevels:[1], fTypes:[0], consumed:[false]};
const choose = overrides => sim.step({...scene,...overrides,memory:[]},()=>0).decisions[0];
assert.equal(choose({}).pathSteps,4);
assert.ok([1,2].includes(choose({}).action));
assert.equal(choose({blocks:[[2,1],[1,0],[3,0]]}).action,0);
assert.equal(choose({locs:[[2,2],[5,5]]}).action,5);
