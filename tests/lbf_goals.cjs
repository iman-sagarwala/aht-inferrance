const assert = require("node:assert/strict");
const fs = require("node:fs");
const code = ["weights", "trial", "oracle"]
  .map(name => fs.readFileSync("docs/" + name + ".js", "utf8")).join("\n");
const {sim, trial} = eval(code + ";({sim:LBF,trial:TrialPolicy})");
const decide = trial.decide;
const calls = [];
trial.decide = (state, id, rng) => {
  calls.push([state.policy, id]);
  return decide(state, id, rng);
};
for (const policy of ["grill", "grillm"]) {
  const locs = [[0,0],[0,1],[1,0],[1,1]];
  const fruits = Array.from({length:100}, (_,i)=>[19-Math.floor(i/10),19-i%10]);
  const state = {policy, locs, levels:[1,2,3,4], fLocs:fruits,
    fLevels:Array(100).fill(2), fTypes:Array(100).fill(1), memory:[],
    consumed:Array(100).fill(false)};
  // A zero draw selects the first positive-probability fruit, here the farthest.
  for (let a=0;a<4;a++) assert.equal(decide(state,a,()=>0).target,0);
  assert.equal(new Set(state.memory).size,4);
  state.consumed.fill(true,0,99);
  for (let a=0;a<4;a++) assert.equal(decide(state,a,()=>0).target,99);
  state.consumed.fill(true);
  for (let a=0;a<4;a++) assert.equal(decide(state,a,()=>0).target,-1);

  calls.length=0;
  const ep=sim.makeEpisode({N:20,nA:4,nF:30,nO:25,T:5,steps:100,seed:0,policy}).episode;
  assert.equal(calls.length,400);
  calls.forEach((call,i)=>assert.deepEqual(call,[policy,i%4]));
  for (const f of ep.frames.slice(0,-1)) {
    assert.equal(f.decisions.length,4);
    for (const d of f.decisions) assert.ok(d.target===-1 || f.consumed[d.target]===false);
  }
  console.log("PASS",policy,"all four robots, distant fruit, 100 slots and idle");
}
