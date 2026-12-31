"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const code = ["weights","trial","oracle"].map(n=>fs.readFileSync("docs/"+n+".js","utf8")).join("\n");
const sim = eval(code+";LBF");
const directions = [[0,0],[-1,0],[1,0],[0,-1],[0,1]];
function bfs(start,goal,blocks) {
  const seen=new Set(blocks), queue=[[...start,0]];
  for(const [y,x,d] of queue) {
    if(y===goal[0]&&x===goal[1]) return d;
    for(const [dy,dx] of directions.slice(1)) {
      const r=y+dy,c=x+dx,k=8*r+c;
      if(r<0||r>=8||c<0||c>=8||seen.has(k)) continue;
      seen.add(k);
      queue.push([r,c,d+1]);
    }
  }
  return Infinity;
}
let seed=7;
function rand(n) {
  seed=(Math.imul(1664525,seed)+1013904223)>>>0;
  return Math.floor(n*seed/2**32);
}
for(let i=0;i<1000;i++) {
  const start=[rand(8),rand(8)], goal=[rand(8),rand(8)];
  const blocks=new Set(Array.from({length:rand(40)},()=>rand(64)));
  blocks.add(start[0]*8+start[1]);
  const path=sim.biPath(8,start,goal,blocks);
  assert.equal(path?.distance??Infinity,bfs(start,goal,blocks));
  if(path?.distance) {
    const next=start.map((v,k)=>v+directions[path.action][k]);
    assert.ok(!blocks.has(next[0]*8+next[1]));
    assert.equal(1+bfs(next,goal,blocks),path.distance);
  }
}
const board={policy:"dispatch",N:7,levels:[1,2,3,3],locs:[[3,2],[2,3],[4,3],[4,4]],
  fLocs:[[3,3]],fTypes:[4],fLevels:[6],blocks:[],consumed:[false]};
assert.deepEqual(sim.step(board).decisions.map(d=>d.action),[5,5,5,0]);
assert.equal(sim.step(board).reward,6);
const solo={...board,locs:[[0,0]],levels:[2],fTypes:[4,4],fLevels:[1,1],
  fLocs:[[6,6],[0,1]],consumed:[false,false]};
assert.equal(sim.step(solo).decisions[0].target,1);
assert.equal(sim.step({...solo,fTypes:[4,0]}).decisions[0].target,0);
assert.equal(sim.step({...solo,fTypes:[4,0],fLevels:[3,1]}).decisions[0].target,1);
assert.equal(sim.step({...solo,fTypes:[4,0],blocks:[[5,6],[6,5]]}).decisions[0].target,1);
assert.equal(sim.step({...board,blocks:[[3,4],[4,3],[2,3]],locs:[[0,0],[1,0],[2,0],[3,0]]}).decisions[0].target,-1);
assert.equal(sim.step({...solo,fTypes:[4,0],remaining:1}).decisions[0].target,1);
const policies=["grill","grillm","baseline","forager","dispatch"];
console.log("seed,"+policies.join(","));
for(let seed=0;seed<10;seed++) {
  let layout;
  const row=[seed];
  for(const policy of policies) {
    const ep=sim.makeEpisode({N:20,nA:4,nF:30,nO:0,T:5,steps:100,seed,policy}).episode;
    const init=[ep.agent_levels,ep.frames[0].locs,ep.fruit_locs,ep.fruit_types,ep.fruit_levels,ep.blocks];
    layout??=init;
    assert.deepEqual(layout,init);
    assert.equal(ep.steps,100);
    if(policy==="dispatch") for(const f of ep.frames.slice(0,-1)) {
      const assigned=f.decisions.filter(d=>d.target>=0);
      assert.equal(new Set(assigned.map(d=>d.cell)).size,assigned.length);
      for(const d of assigned) {
        assert.ok(!f.consumed[d.target]);
        const ability=f.decisions.reduce((v,x,a)=>v+(x.target===d.target?ep.agent_levels[a]:0),0);
        assert.ok(ability>=ep.fruit_levels[d.target]);
        assert.equal(ability,d.ability);
      }
    }
    row.push(ep.frames.at(-1).ret);
  }
  console.log(row.join(","));
}
