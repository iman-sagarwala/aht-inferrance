const assert = require("node:assert/strict");
const {step, makeEpisode} = require("../docs/oracle.js");
const orange = {
  N:7, locs:[[5,4],[4,5],[6,5],[6,6]], levels:[1,2,3,3],
  blocks:[], fTypes:[1], fLocs:[[5,5]], fLevels:[6], consumed:[false]
};
let result = step(orange);
assert.deepEqual(result.decisions.map(d=>d.action), [5,5,5,1]);
assert.equal(result.reward, 4);
assert.ok(result.consumed[0]);

// The diagonal agent increases estimated strength but cannot load until it moves.
const hard = {...orange, fLevels:[9]};
result = step(hard);
assert.ok(result.decisions.every(d => d.ability===9));
assert.equal(result.reward, 0);
assert.equal(step({...hard, locs:result.locs}).reward, 4);
const remote = step({...hard,locs:[...hard.locs.slice(0,3),[3,5]]});
assert.equal(remote.decisions[0].target,0);
assert.equal(remote.reward,0);
assert.equal(step({...hard,fLevels:[10]}).decisions[0].target,-1);

const pair = {...orange,locs:[[2,2],[4,2]],levels:[2,1],fLocs:[[3,4],[0,2]],
              fTypes:[0,0],fLevels:[1,1],consumed:[false,false]};
assert.equal(step(pair).decisions[0].target,0);
assert.equal(step({...pair,blocks:[[3,3]]}).decisions[0].target,1);
assert.equal(step({...pair,blocks:[[3,3]],fTypes:[3,0],fLevels:[1,2]}).decisions[0].target,0);
assert.equal(step({...pair,locs:[[3,2],[3,3]]}).decisions[0].distance,3);
const cfg = {N:8,nA:4,nF:6,T:3,nO:4,steps:30,seed:42};
const agents = [1,2,3,3].map(level=>({level}));
const ep = makeEpisode({...cfg,agentCfg:agents});
assert.deepEqual(ep,makeEpisode({...cfg,agentCfg:agents.map(a=>({...a,prefs:[0,0,0],random:true}))}));
assert.ok(ep.episode.frames[0].decisions.length===4);
console.log("Browser Oracle checks passed");

// Midpoint is [3,4], so both baseline agents target the eastern fruit.
// A* now uses the same shared ranking even if an agent is already beside another fruit.
const split = {...pair,locs:[[3,2],[3,6]], fLocs:[[3,1],[3,5]]};
assert.deepEqual(step(split).decisions.map(d=>d.target),[1,1]);
const original = step({...split,policy:"baseline"});
assert.deepEqual(original.decisions.map(d=>d.target),[1,1]);
assert.deepEqual(original.decisions.map(d=>d.action),[4,5]);
assert.equal(original.reward,2);
const distant = {...split, levels:[1,1], fTypes:[3,0], fLevels:[2,1]};
assert.equal(step(distant).decisions[0].target,0);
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

// Reproduce the initial no-target stall with a distant orange and pear.
// Each agent must now see a reachable target even with nobody near a fruit.
const orchard = {
  N:8,locs:[[4,6],[5,5]],levels:[2,1],blocks:[[3,1],[4,2],[5,3],[7,5]],
  fLocs:[[4,3],[6,1]],fTypes:[1,1],fLevels:[3,3],consumed:[false,false]
};
const start = step(orchard);
assert.ok(start.decisions.every(d=>d.ability===3 && d.target>=0 && d.action!==0));
assert.equal(start.reward,0);

// Both agents approach and load a single distant fruit from different sides.
let shared = {...orchard,blocks:[],locs:[[4,0],[4,6]],fLocs:[[4,3]],fLevels:[3],consumed:[false]};
for(let i=0;i<3;i++) shared={...shared,...step(shared)};
assert.equal(shared.reward,4);
assert.equal(shared.consumed[0],true);

// The obstacle makes the nearer eastern fruit slower from the midpoint.
assert.equal(step({...pair,blocks:[[3,3]],policy:"baseline"}).decisions[0].target,0);
let replay=orchard, total=0;
for(let tick=1;tick<=20;tick++){
  replay={...replay,...step(replay)};
  total+=replay.reward;
  if(tick===8) assert.deepEqual(replay.consumed,[true,false]);
  if(replay.consumed.every(Boolean)) {console.log("Collected both at step",tick); break;}
}
assert.equal(total,8);

for (const policy of ["baseline","oracle"]) {
  const mixed={...split,policy,fTypes:[3,0],fLevels:[1,3]};
  assert.deepEqual(step(mixed).decisions.map(d=>d.target),[0,0]);
  assert.equal(step(mixed).reward,10);
  assert.equal(step({...mixed,fLevels:[4,3]}).decisions[0].target,1);
  for (const [type,points] of [2,4,6,10,5].entries()) {
    for (const level of [1,6]) {
      const board={...orange,policy,fLevels:[level],fTypes:[type]};
      const loaded=step(board);
      assert.equal(loaded.reward,points);
      assert.equal(step({...board,...loaded}).reward,0);
    }
  }
}
console.log("Fixed rewards and ability thresholds passed");
