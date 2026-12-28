"use strict";

// Shared by the simulator and the setup preview. Coordinates are [row, column].
const LBF = (() => {
  const moves = [[0,0], [-1,0], [1,0], [0,-1], [0,1], [0,0]];
  const actions = ["None", "North", "South", "West", "East", "Load"];
  const manhattan = (a,b) => Math.abs(a[0]-b[0]) + Math.abs(a[1]-b[1]);
  const id = (p,n) => p[0]*n + p[1];

  // A* to any orthogonal loading square. Equal priorities use row-major order
  // as in the Python Oracle. A move costs one step, with no reward penalty.
  function route(n, start, fruit, blocked) {
    const source = id(start,n);
    const cost = new Int32Array(n*n).fill(2147483647);
    cost[source] = 0;
    const queue = [{cell:source, g:0, first:5, priority:0}];
    while (queue.length) {
      const {cell,g,first} = queue.pop();
      if (g !== cost[cell]) continue;
      const r = Math.floor(cell/n), c = cell%n;
      if (manhattan([r,c], fruit) === 1) return {distance:g, action:first};
      for (let a=1; a<=4; a++) {
        const y = r+moves[a][0], x = c+moves[a][1], next = y*n+x;
        if (x<0 || y<0 || x>=n || y>=n || blocked.has(next) || g+1>=cost[next]) continue;
        cost[next] = g+1;
        const priority = (g+1 + manhattan([y,x],fruit)-1)*n*n + next;
        let lo=0, hi=queue.length;
        while (lo<hi) {
          const mid = (lo+hi) >> 1;
          if (queue[mid].priority > priority) lo=mid+1;
          else hi=mid;
        }
        queue.splice(lo,0,{cell:next, g:g+1, first:g ? first : a, priority});
      }
    }
    return {distance:Infinity, action:0};
  }

  function decide(s, a, blocked) {
    const {N,locs,levels,fLocs,fLevels,consumed} = s;
    let best = {target:-1, value:0, distance:Infinity, action:0};
    fLocs.forEach((fruit,i) => {
      if (consumed[i] || fLevels[i] < best.value) return;
      // Count self once at any distance and teammates in the eight surrounding cells.
      let ability = levels[a];
      locs.forEach(([r,c],b) => {
        if (a!==b && Math.max(Math.abs(r-fruit[0]),Math.abs(c-fruit[1]))<=1)
          ability += levels[b];
      });
      if (ability < fLevels[i]) return;
      const path = route(N,locs[a],fruit,blocked);
      if (!Number.isFinite(path.distance)) return;
      if (fLevels[i]>best.value || path.distance<best.distance)
        best = {target:i, value:fLevels[i], ability, ...path};
    });
    return best;
  }

  // Port of original_oracle_policy: team midpoint, team strength and greedy moves.
  function baseline(s, blocked, random) {
    const {N,locs,levels,fLocs,fLevels,consumed} = s;
    const ability = levels.reduce((sum,x)=>sum+x,0);
    const centre = [0,1].map(axis => {
      const mean = locs.reduce((sum,p)=>sum+p[axis],0)/locs.length;
      // jnp.round breaks exact ties toward the even integer.
      return mean%1===0.5 ? 2*Math.round(mean/2) : Math.round(mean);
    });
    let target = -1, value = 0, distance = Infinity;
    fLocs.forEach((fruit,i) => {
      if (consumed[i] || fLevels[i]>ability) return;
      const d = manhattan(centre,fruit);
      if (fLevels[i]>value || (fLevels[i]===value && d<distance)) {
        target=i; value=fLevels[i]; distance=d;
      }
    });
    const choice = {target,value,distance,ability};
    if (target<0) return locs.map(()=>({...choice,action:0}));
    const fruit=fLocs[target];
    // The original greedy helper excludes every fruit position, even after collection.
    const taken = new Set(blocked);
    fLocs.forEach(p=>taken.add(id(p,N)));
    const sides = moves.slice(1,5).map(([dy,dx])=>[fruit[0]+dy,fruit[1]+dx]);
    return locs.map(pos => {
      const axis = random(2);
      if (manhattan(pos,fruit)===1) return {...choice,action:5};
      let closest=sides[0], best=Infinity;
      for (const p of sides) {
        if (p.some(x=>x<0 || x>=N) || taken.has(id(p,N))) continue;
        const d=manhattan(pos,p);
        if (d<best) { closest=p; best=d; }
      }
      const v=closest[0]===pos[0] ? 0 : closest[0]<pos[0] ? 1 : 2;
      const h=closest[1]===pos[1] ? 0 : closest[1]<pos[1] ? 3 : 4;
      return {...choice,action:v && h ? (axis ? h : v) : v || h};
    });
  }

  function step(s, random = () => 0) {
    const {N,locs,blocks,levels,fLocs,fLevels,consumed} = s;
    const blocked = new Set([...blocks,...locs].map(p => id(p,N)));
    fLocs.forEach((p,i) => { if (!consumed[i]) blocked.add(id(p,N)); });
    // All agents see the same pre-move state.
    const decisions = s.policy==="baseline" ? baseline(s,blocked,random)
      : locs.map((_,a) => s.policy==="grill" || s.policy==="grillm"
        ? TrialPolicy.decide(s,a,random) : decide(s,a,blocked));
    const next = locs.map((p,a) => {
      const d = moves[decisions[a].action], q = [p[0]+d[0],p[1]+d[1]];
      if (q.some(x=>x<0 || x>=N) || blocked.has(id(q,N))) return p;
      blocked.add(id(q,N));
      return q;
    });
    let reward = 0;
    const collected = consumed.map((done,i) => {
      if (done) return true;
      const strength = locs.reduce((sum,p,a) =>
        sum + (decisions[a].action===5 && manhattan(p,fLocs[i])===1 ? levels[a] : 0), 0);
      if (strength < fLevels[i]) return false;
      reward += fLevels[i];
      return true;
    });
    return {locs:next, consumed:collected, decisions, reward};
  }

  function makeEpisode({N,nA,nF,nO,T,steps,seed,agentCfg,policy="oracle"}) {
    let state = seed >>> 0;
    function random(n) {
      state = (state+0x6D2B79F5) >>> 0;
      let t = Math.imul(state ^ (state>>>15), state|1);
      t ^= t + Math.imul(t ^ (t>>>7), t|61);
      return Math.floor(n*((t ^ (t>>>14))>>>0)/4294967296);
    }
    const levels = agentCfg ? agentCfg.map(a=>a.level) : Array.from({length:nA},()=>1+random(4));
    const cells = Array.from({length:N*N},(_,i)=>[Math.floor(i/N),i%N]);
    for (let i=cells.length-1;i>0;i--) {
      const j=random(i+1);
      [cells[i],cells[j]]=[cells[j],cells[i]];
    }
    const blocks=cells.splice(0,nO), locs=cells.splice(0,nA);
    const fTypes=Array.from({length:nF},()=>random(T));
    const total=levels.reduce((s,v)=>s+v,0);
    const fLevels=Array.from({length:nF},()=>1+random(agentCfg ? total : Math.min(7,total)));
    const fLocs=[];
    for (let i=0;i<nF;i++) {
      const k=cells.findIndex(p=>fLocs.every(f=>manhattan(p,f)>=3));
      fLocs.push(cells.splice(Math.max(0,k),1)[0]);
    }
    const frames=[{locs,consumed:Array(nF).fill(false),ret:0}];
    const board={N,levels,blocks,fLocs,fLevels,fTypes,policy,memory:[]};
    for (let t=0;t<steps;t++) {
      const prev=frames[t];
      const result=step({...board,locs:prev.locs,consumed:prev.consumed},random);
      prev.decisions=result.decisions;
      frames.push({locs:result.locs, consumed:result.consumed, ret:prev.ret+result.reward,
        action:result.decisions[0].action, mate_action:result.decisions[1].action});
      if (result.consumed.every(Boolean)) break;
    }
    return {
      meta:{grid_size:N,n_fruits:nF,fruit_names:["apple","orange","pear","mango","plum"].slice(0,T),action_names:actions},
      episode:{seed,policy,steps:frames.length-1,max_reward:fLevels.reduce((s,v)=>s+v,0),
        agent_levels:levels,blocks,fruit_locs:fLocs,fruit_types:fTypes,fruit_levels:fLevels,frames}
    };
  }
  return {step,makeEpisode};
})();
if (typeof module !== "undefined") module.exports = LBF;
