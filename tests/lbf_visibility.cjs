"use strict";
const assert=require("node:assert/strict"), fs=require("node:fs");
const code=["weights","trial","oracle"].map(n=>fs.readFileSync("docs/"+n+".js","utf8")).join("\n");
const sim=eval(code+";LBF");
const policies=["grill","grillm","baseline","dispatch","forager_full_support","forager_r3","forager"];
console.log(["seed",...policies,"full_failed_loads","r3_failed_loads","local_support_failed_loads","full_fruit","r3_fruit","local_support_fruit"].join(","));
for(let seed=0;seed<50;seed++){
  const row=[seed], fails=[], counts=[];
  let initial;
  for(const name of policies){
    const fullVisibility=name!=="forager_r3", policy=name.startsWith("forager")?"forager":name;
    const overrides=name==="forager_full_support"?{supportRadius:19}:name==="forager_r3"?{fullVisibility:false}:{};
    const ep=sim.makeEpisode({N:20,nA:4,nO:0,nF:30,T:5,steps:100,seed,policy,...overrides}).episode;
    const layout=[ep.agent_levels,ep.frames[0].locs,ep.fruit_locs,ep.fruit_types,ep.fruit_levels,ep.blocks];
    initial??=layout;
    assert.deepEqual(layout,initial);
    assert.equal(ep.steps,100);
    row.push(ep.frames.at(-1).ret);
    if(policy!=="forager") continue;
    assert.equal(ep.radius,fullVisibility?19:3);
    let failed=0;
    for(let t=0;t<100;t++){
      const frame=ep.frames[t];
      for(const [a,d] of frame.decisions.entries()){
        const expected=name==="forager_full_support"?19:3;
        assert.equal(frame.foragerAudit[a].supportRadius,expected);
        const power=frame.locs.reduce((sum,p,i)=>sum+(p.every((v,k)=>Math.abs(v-frame.locs[a][k])<=expected)?ep.agent_levels[i]:0),0);
        assert.equal(frame.foragerAudit[a].ability,power);
        if(d.action===5 && !ep.frames[t+1].consumed[d.target]) failed++;
      }
    }
    fails.push(failed);
    counts.push(ep.frames.at(-1).consumed.filter(Boolean).length);
  }
  console.log([...row,...fails,...counts].join(","));
}
