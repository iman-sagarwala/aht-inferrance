const assert = require("node:assert/strict");
const fs = require("node:fs");
const code = ["weights", "trial", "oracle"]
  .map(name => fs.readFileSync("docs/" + name + ".js", "utf8")).join("\n");
const sim = eval(code + ";LBF");
const totals = {grill: 0, grillm: 0, forager: 0, baseline: 0};
const previous = {...totals};
const seeds = 50;
const csv = process.argv.includes("--csv");
if (csv) console.log("seed,grill,grillm,forager,baseline");
const boardConfig = process.argv.includes("--small")
  ? {N:8, nA:2, nF:5, nO:0}
  : {N:20, nA:4, nF:30, nO:0};
const stats = Object.fromEntries(Object.keys(totals).map(policy =>
  [policy, {fruits:0, clears:0, loaders:Array(boardConfig.nA).fill(0), joint:0, learnedRuns:0}]));
for (let seed = 0; seed < seeds; seed++) {
  let board;
  const scores = [seed];
  for (const policy of Object.keys(totals)) {
    const {frames, steps, policy: selected, radius, fullVisibility, supportRadius, ...init} = sim.makeEpisode({
      ...boardConfig, T: 5, steps: 100, seed, policy
    }).episode;
    assert.equal(steps, 100);
    assert.deepEqual(init.blocks, []);
    if (boardConfig.N === 20) {
      const original = sim.makeEpisode({...boardConfig, nO:25, T:5, seed, policy}).episode;
      const {frames: oldFrames, blocks, steps: oldSteps, policy: oldPolicy, radius: oldRadius, fullVisibility: oldFull, supportRadius: oldSupport, ...oldInit} = original;
      assert.equal(oldFull,fullVisibility); assert.equal(oldSupport,supportRadius); assert.equal(oldRadius,radius); assert.equal(blocks.length,25);
      assert.deepEqual({...oldInit, blocks:[]}, init);
      assert.deepEqual(oldFrames[0].locs,frames[0].locs);
      previous[policy] += oldFrames.at(-1).ret;
    }
    assert.equal(selected, policy); if (policy==="forager") assert.deepEqual([fullVisibility,radius,supportRadius],[true,boardConfig.N-1,3]);
    const scenario = [init, frames[0].locs];
    board ??= scenario;
    assert.deepEqual(board, scenario);
    for (const frame of frames) {
      const points = init.fruit_types.reduce((sum, type, i) =>
        sum + (frame.consumed[i] ? [1, 2, 3, 4, 6][type] : 0), 0);
      assert.equal(frame.ret, points);
    }
    const row = stats[policy];
    if (frames.at(-1).consumed.every(Boolean)) row.clears++;
    if (policy==="forager") {
      for (const f of frames.slice(0,-1)) {
        assert.equal(f.decisions.length,boardConfig.nA);
        assert.ok(f.decisions.every(d=>Array.isArray(d.known) && d.mode));
      }
      if (frames.some(f=>f.decisions?.some(d=>d.mode==="points/step"))) row.learnedRuns++;
    }
    for (let t=1; t<frames.length; t++) {
      const prev = frames[t-1];
      frames[t].consumed.forEach((done,i)=>{
        if (!done || prev.consumed[i]) return;
        row.fruits++;
        const [y,x] = init.fruit_locs[i];
        let loaders=0;
        prev.locs.forEach(([r,c],a)=>{
          if (prev.decisions[a].action===5 && Math.abs(y-r)+Math.abs(x-c)===1) {
            row.loaders[a]++;
            loaders++;
          }
        });
        assert.ok(loaders>0);
        if (loaders>=2) row.joint++;
      });
    }
    scores.push(frames.at(-1).ret);
    totals[policy] += frames.at(-1).ret;
  }
  if (csv) console.log(scores.join(","));
}
for (const [policy, total] of Object.entries(totals)) {
  console.error(policy, "open",total / seeds,"blocked",boardConfig.N===20 ? previous[policy]/seeds : "n/a", JSON.stringify(stats[policy]));
}
