const assert = require("node:assert/strict");
const fs = require("node:fs");
const code = ["weights", "trial", "oracle"]
  .map(name => fs.readFileSync("docs/" + name + ".js", "utf8")).join("\n");
const sim = eval(code + ";LBF");
const totals = {grill: 0, grillm: 0, baseline: 0, oracle: 0};
const seeds = 50;
for (let seed = 0; seed < seeds; seed++) {
  let board;
  for (const policy of Object.keys(totals)) {
    const {frames, steps, policy: selected, ...init} = sim.makeEpisode({
      N: 8, nA: 2, nF: 5, T: 5, nO: 6, steps: 30, seed, policy
    }).episode;
    assert.equal(selected, policy);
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
