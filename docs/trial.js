"use strict";
// Inference for the four-agent GRILL / GRILL-M trial checkpoints exported by train_comparison.py.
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
  function decide(s,a,random) {
    const w=LBFWeights, p=s.locs[a];
    const dist=q=>Math.abs(q[0]-p[0])+Math.abs(q[1]-p[1]);
    // Mirror lbf_policy.observe. Each active fruit gets its own score.
    let mate=a===0?1:0;
    s.locs.forEach((q,i)=>{if(i!==a && dist(q)<dist(s.locs[mate])) mate=i;});
    const agents=s.locs.map(([r,c],i)=>[r/20,c/20,s.levels[i]/4]);
    const team=agents[a].map((_,k)=>agents.reduce((v,row,i)=>v+(i===a?0:row[k]),0)/(agents.length-1));
    const mean=Array(14).fill(0);
    let count=0;
    const candidates=s.fLocs.map((q,i)=>{
      if(s.consumed[i]) return null;
      const d=dist(q), gap=s.fLevels[i]-s.levels[a], other=s.locs[mate];
      const row=[(q[0]-p[0])/20,(q[1]-p[1])/20,d/20,1/Math.max(d,1),Number(d===1),
        gap/7,Number(gap<=0),(Math.abs(q[0]-other[0])+Math.abs(q[1]-other[1]))/20,
        Number(gap<=s.levels[mate]),...[0,1,2,3,4].map(t=>Number(t===s.fTypes[i]))];
      row.forEach((v,k)=>mean[k]+=v);
      count++;
      return row;
    });
    candidates.push(Array(14).fill(0)); // Idle.
    const obs=agents[a].concat(agents[mate],team,mean.map(v=>v/Math.max(count,1)));
    const m=s.memory[a] ||= {h:Array(64).fill(0),c:Array(64).fill(0),last:0};
    const x=s.policy==="grillm"?obs.concat(embed(obs,m,w.encoder)):obs;
    const net=w[s.policy];
    const scores=candidates.map(row=>{
      if(!row) return -Infinity;
      const h=dense(row.concat(x),net.Dense_0).map(swish);
      return dense(dense(h,net.Dense_1).map(swish),net.Dense_2)[0];
    });
    const max=Math.max(...scores), probs=scores.map(v=>Math.exp(v-max));
    let draw=random(4294967296)/4294967296*probs.reduce((a,b)=>a+b,0);
    const goal=probs.findIndex(v=>(draw-=v)<0);
    if(goal===s.fLocs.length || goal<0) {m.last=0;return {target:-1,action:0};}
    const target=goal, q=s.fLocs[target], dy=q[0]-p[0], dx=q[1]-p[1];
    const inputs=[Math.sign(dy),Math.sign(dx),Math.abs(dy)/20,Math.abs(dx)/20,Number(dist(q)===1)];
    const moves=logits(inputs,w.controller);
    m.last=moves.indexOf(Math.max(...moves));
    return {target,action:m.last};
  }
  return {decide};
})();
if (typeof module!=="undefined") module.exports=TrialPolicy;
