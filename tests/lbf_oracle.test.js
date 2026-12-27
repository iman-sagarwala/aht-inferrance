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
