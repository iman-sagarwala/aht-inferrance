"use strict";
// Inference for the NEW5 / NEW6 trial checkpoints exported by train_comparison.py.
const TrialPolicy = (() => {
  const sigmoid = x => 1/(1+Math.exp(-x));
  const swish = x => x*sigmoid(x);
  function dense(x, layer) {
    const y = layer.bias ? layer.bias.slice() : Array(layer.kernel[0].length).fill(0);
    for (let i=0; i<x.length; i++) {
      const row = layer.kernel[i], xi=x[i];
      for (let j=0; j<y.length; j++) y[j]+=xi*row[j];
    }
    return y;
  }
  function logits(x,net) {
    const h=dense(x,net.features.Dense_0).map(swish);
    return dense(dense(h,net.features.Dense_1).map(swish),net.action_logits);
  }
  function embed(obs, memory, encoder) {
    const input=obs.concat(Array.from({length:6},(_,i)=>Number(i===memory.last)));
    const cell=Object.values(encoder.ScannedLSTM_0)[0];
    function gate(name,activation) {
      const a=dense(input,cell["i"+name]), b=dense(memory.h,cell["h"+name]);
      return a.map((v,i)=>activation(v+b[i]));
    }
    const f=gate("f",sigmoid), g=gate("g",Math.tanh), i=gate("i",sigmoid), o=gate("o",sigmoid);
    memory.c=memory.c.map((v,k)=>f[k]*v+i[k]*g[k]);
    memory.h=memory.c.map((v,k)=>o[k]*Math.tanh(v));
    return dense(dense(memory.h,encoder.Dense_0).map(v=>Math.max(0,v)),encoder.Dense_1).map(sigmoid);
  }
  function decide(s,a,random,pathTo) {
    const w=LBFWeights, p=s.locs[a];
    const dist=q=>Math.abs(q[0]-p[0])+Math.abs(q[1]-p[1]);
    // The repository actor has five fruit slots and one idle goal.
    const slots=s.fLocs.map((_,i)=>i);
    if(slots.length>5) slots.sort((i,j)=>Number(s.consumed[i])-Number(s.consumed[j]) ||
      dist(s.fLocs[i])-dist(s.fLocs[j]));
    const obs=[];
    for(let k=0;k<5;k++){
      const i=slots[k];
      if(i===undefined || s.consumed[i]) obs.push(-1,-1,-1,-1,-1,-1,-1,-1);
      else obs.push(...s.fLocs[i],s.fLevels[i],...[0,1,2,3,4].map(t=>Number(t===s.fTypes[i])));
    }
    let mate=a===0?1:0;
    s.locs.forEach((q,i)=>{if(i!==a && dist(q)<dist(s.locs[mate])) mate=i;});
    obs.push(...p,s.levels[a],...s.locs[mate],s.levels[mate]);
    const m=s.memory[a] ||= {h:Array(64).fill(0),c:Array(64).fill(0),last:0};
    const model=s.policy==="grillm_astar"?"grillm":s.policy;
    const x=model==="grillm"?obs.concat(embed(obs,m,w.encoder)):obs;
    const scores=logits(x,w[model]);
    for(let k=0;k<5;k++) if(slots[k]===undefined || s.consumed[slots[k]]) scores[k]=-Infinity;
    const max=Math.max(...scores), probs=scores.map(v=>Math.exp(v-max));
    let draw=random(4294967296)/4294967296*probs.reduce((a,b)=>a+b,0);
    const goal=probs.findIndex(v=>(draw-=v)<0);
    if(goal===5 || goal<0) {m.last=0;return {target:-1,action:0};}
    const target=slots[goal], q=s.fLocs[target], dy=q[0]-p[0], dx=q[1]-p[1];
    if(pathTo){
      // Keep the sampled goal even when the loading cells are blocked.
      const path=pathTo(target);
      m.last=path.action;
      return {target,action:m.last,pathSteps:Number.isFinite(path.distance)?path.distance:null};
    }
    const inputs=[Math.sign(dy),Math.sign(dx),Math.abs(dy)/8,Math.abs(dx)/8,Number(dist(q)===1)];
    const moves=logits(inputs,w.controller);
    m.last=moves.indexOf(Math.max(...moves));
    return {target,action:m.last};
  }
  return {decide};
})();
if (typeof module!=="undefined") module.exports=TrialPolicy;
