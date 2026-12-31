const assert = require("node:assert/strict");
const {step, makeEpisode} = require("../docs/oracle.js");
const memory = [];
function tick(fLocs, fTypes, options={}) {
  return step({policy:"forager", N:15, blocks:[], locs:[[6,6],[12,12]],
    levels:[2,1], fLocs, fTypes, consumed:fTypes.map(()=>false),
    fLevels:fTypes.map(()=>1), memory, ...options});
}
const fruits = [[6,7],[9,6]];
const cold = tick(fruits,[0,3]);
assert.equal(cold.decisions[0].target,0);
assert.deepEqual(cold.decisions[0].known,[]);
assert.deepEqual(memory[1].stats,{});
assert.equal(tick([[6,7]],[3]).reward,4);
const warm = tick(fruits,[0,3]).decisions[0];
assert.equal(warm.target,1);
assert.equal(warm.mode,"points/step");
assert.deepEqual(warm.known,[[0,1,1],[3,4,1]]);
assert.equal(tick([[3,3]],[2],{memory:[]}).decisions[0].target,0);
assert.equal(tick([[2,6]],[2],{memory:[],fullVisibility:false}).decisions[0].target,-1);
// A wall across the full sight window cannot be bypassed using hidden cells.
assert.equal(tick([[0,0]],[2],{memory:[]}).decisions[0].target,0);
const wall = Array.from({length:7},(_,i)=>[3+i,7]);
assert.equal(tick([[6,9]],[1],{memory:[],fullVisibility:false,blocks:wall}).decisions[0].target,-1);
// Open a gap and close it again. Replan on each tick from the current view.
const replanning=[];
const gap=blocks=>tick([[6,9]],[1],{memory:replanning,fullVisibility:false,blocks}).decisions[0];
assert.equal(gap(wall.slice(1)).action,1);
assert.equal(gap(wall.slice(0,-1)).action,2);
assert.equal(gap(wall).target,-1);
const shared = [];
// Opposite sides are two cells apart. A diagonal teammate is one cell away.
const opposite=tick([[6,7]],[4],{memory:[],locs:[[6,6],[6,8]],fLevels:[3]});
assert.equal(opposite.reward,6);
for(const fullVisibility of [false,true]){
  for(const delta of [3,4]){
    const result=tick([[6,7]],[4],{memory:[],fullVisibility,locs:[[6,6],[6+delta,6+delta]],fLevels:[3]});
    assert.equal(result.decisions[0].target,delta===3?0:-1);
    assert.equal(result.reward,0);
  }
}
assert.equal(tick([[6,7]],[4],{memory:shared,locs:[[6,6],[5,7]],fLevels:[3]}).reward,6);
assert.equal(tick([[6,9]],[4],{memory:[],locs:[[6,6],[5,6]],fLevels:[3]}).decisions[0].target,0);
for (const m of shared) assert.deepEqual(m.stats[4],[6,1]);
const travel=[];
for(let x=9;x<=14;x++){
  const move=tick([[0,0]],[1],{memory:travel,fullVisibility:false,locs:[[6,x],[14,0]]});
  assert.equal(move.decisions[0].action,x===14?2:4);
}
// Eastbound, with west open. Prefer a legal quarter turn even if visited.
const corridor=[];
const explore=blocks=>tick([],[],{memory:corridor,blocks}).decisions[0].action;
assert.equal(explore([]),4);
corridor[0].visits[5*15+6]=3;
assert.equal(explore([[6,7],[7,6]]),1);
assert.equal(explore([]),1);
const dead=[[5,6],[6,5],[6,7]];
assert.equal(explore(dead),0);
assert.equal(explore(dead),2);
assert.equal(explore([]),2);
const blocked=tick([[6,9],[9,6]],[3,0],{blocks:[[6,7]],memory:[]});
assert.equal(blocked.decisions[0].target,1);
const cfg={N:10,nA:2,nF:14,nO:3,T:3,steps:60,policy:"forager"};
for(let seed=0;seed<100;seed++){
  const ep=makeEpisode({...cfg,seed}).episode;
  const i=ep.frames.findIndex(f=>f.decisions?.some(d=>d.mode==="points/step"));
  if(i>=0){console.log("Learned choice",seed,i);break;}
  assert.ok(seed<99);
}
console.log("PASS visibility, learning, private memory, shared loading, exploration and routing");

// Exploration stops immediately for a reachable fruit behind the agent.
const turnMemory=[];
assert.equal(tick([],[],{memory:turnMemory}).decisions[0].action,4);
assert.equal(tick([[6,4]],[3],{memory:turnMemory}).decisions[0].action,3);
assert.equal(tick(fruits,[0,4]).decisions[0].target,1);
const failMemory=[];
const failed=()=>tick(fruits,[1,2],{memory:failMemory,locs:[[6,6],[5,5]],fLevels:[3,1]});
for(let i=0;i<5;i++){
  const result=failed();
  assert.equal(result.decisions[0].action,5);
  assert.equal(result.consumed[0],false);
}
for(let i=0;i<5;i++) assert.equal(failed().decisions[0].target,1);
assert.equal(failed().decisions[0].target,0);
assert.deepEqual(failMemory[0].stats,{});

const dirs=[[0,0],[-1,0],[1,0],[0,-1],[0,1]];
for(let seed=0;seed<50;seed++){
  const ep=makeEpisode({N:8,nA:2,nF:5,T:5,nO:6,steps:30,seed,policy:"forager"}).episode;
  const headings=[0,0], turns=[4,2,3,1];
  for(const frame of ep.frames.slice(0,-1)){
    const taken=[...ep.blocks,...frame.locs,...ep.fruit_locs.filter((_,i)=>!frame.consumed[i])];
    frame.decisions.forEach(({action},a)=>{
      if(action===5) return;
      const h=headings[a], [y,x]=frame.locs[a];
      const free=d=>{
        const r=y+dirs[d][0], c=x+dirs[d][1];
        return r>=0&&r<8&&c>=0&&c<8&&!taken.some(([i,j])=>r===i&&c===j);
      };
      if(frame.decisions[a].target<0 && h && free(h)) assert.equal(action,h);
      if(frame.decisions[a].target<0 && h && action && action!==h) assert.ok((turns.indexOf(action)-turns.indexOf(h))%2);
      if(action) assert.ok(free(action));
      headings[a]=action||turns[(turns.indexOf(h||[4,2][a])+1)%4];
    });
  }
}
console.log("PASS both robots hold headings and make quarter turns across 50 seeds");
