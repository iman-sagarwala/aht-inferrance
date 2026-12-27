const assert = require("node:assert/strict");
const {step, makeEpisode} = require("../docs/oracle.js");
const orange = {
  N:7, locs:[[5,4],[4,5],[6,5],[6,6]], levels:[1,2,3,3],
  blocks:[], fLocs:[[5,5]], fLevels:[6], consumed:[false]
};
let result = step(orange);
assert.deepEqual(result.decisions.map(d=>d.action), [5,5,5,1]);
assert.equal(result.reward, 6);
assert.ok(result.consumed[0]);

// The diagonal agent increases estimated strength but cannot load until it moves.
const hard = {...orange, fLevels:[9]};
result = step(hard);
assert.ok(result.decisions.every(d => d.ability===9));
assert.equal(result.reward, 0);
assert.equal(step({...hard, locs:result.locs}).reward, 9);
assert.equal(step({...hard,locs:[...hard.locs.slice(0,3),[3,5]]}).decisions[0].target,-1);

const pair = {...orange,locs:[[3,2],[0,0]],levels:[2,1],fLocs:[[3,4],[0,2]],
              fLevels:[1,1],consumed:[false,false]};
assert.equal(step(pair).decisions[0].target,0);
assert.equal(step({...pair,blocks:[[3,3]]}).decisions[0].target,1);
assert.equal(step({...pair,blocks:[[3,3]],fLevels:[2,1]}).decisions[0].target,0);
assert.equal(step({...pair,locs:[[3,2],[3,3]]}).decisions[0].target,1);
const cfg = {N:8,nA:4,nF:6,T:3,nO:4,steps:30,seed:42};
const agents = [1,2,3,3].map(level=>({level}));
const ep = makeEpisode({...cfg,agentCfg:agents});
assert.deepEqual(ep,makeEpisode({...cfg,agentCfg:agents.map(a=>({...a,prefs:[0,0,0],random:true}))}));
assert.ok(ep.episode.frames[0].decisions.length===4);
console.log("Browser Oracle checks passed");

// Midpoint is [3,4], so both baseline agents target the eastern fruit.
// The western agent using A* would load the fruit immediately to its west.
const split = {...pair,locs:[[3,2],[3,6]], fLocs:[[3,1],[3,5]]};
assert.deepEqual(step(split).decisions.map(d=>d.target),[0,1]);
const original = step({...split,policy:"baseline"});
assert.deepEqual(original.decisions.map(d=>d.target),[1,1]);
assert.deepEqual(original.decisions.map(d=>d.action),[4,5]);
assert.equal(original.reward,1);
const distant = {...split, levels:[1,1], fLevels:[2,1]};
assert.equal(step(distant).decisions[0].target,1);
assert.equal(step({...distant,policy:"baseline"}).decisions[0].target,0);
const comparison = {...cfg,agentCfg:agents,policy:"baseline"};
const before = ep.episode, after = makeEpisode(comparison).episode;
for (const prop of ["agent_levels","fruit_levels","fruit_types","fruit_locs","blocks"])
  assert.deepEqual(before[prop],after[prop]);
assert.deepEqual(before.frames[0].locs,after.frames[0].locs);
assert.deepEqual(after,makeEpisode(comparison).episode);
assert.ok(after.frames.slice(0,-1).every(frame =>
  frame.decisions.length===4 && new Set(frame.decisions.map(d=>d.target)).size===1));
console.log("Baseline, shared policy and identical board checks passed");
