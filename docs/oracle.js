"use strict";

// Shared by the simulator and the setup preview. Coordinates are [row, column].
const LBF = (() => {
  const episodeSteps = 100;
  const rewards = [1,2,3,4,6]; // apple, orange, pear, mango, plum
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

  function midpoint(locs) {
    return [0,1].map(axis => {
      const mean = locs.reduce((sum,p)=>sum+p[axis],0)/locs.length;
      // jnp.round breaks exact ties toward the even integer.
      return mean%1===0.5 ? 2*Math.round(mean/2) : Math.round(mean);
    });
  }

  /* Archived five-cell visibility and random exploration experiment.
  function teamOracle(s, blocked, random) {
    const {
      N, locs, levels, blocks,
      fLocs, fLevels, consumed,
      radius = 5
    } = s;

    const terrain = new Set(
      blocks.map(p => id(p, N))
    );

    fLocs.forEach((p, i) => {
      if (!consumed[i]) terrain.add(id(p, N));
    });

    return locs.map((pos, agentIdx) => {

      // Visibility including diagonals
      const canSee = p =>
        Math.max(
          Math.abs(p[0] - pos[0]),
          Math.abs(p[1] - pos[1])
        ) <= radius;

      // Visible teammates, including self
      const visible = locs.map(canSee);

      // Local combined ability
      const ability = levels.reduce(
        (sum, level, i) =>
          sum + (visible[i] ? level : 0),
        0
      );

      // Local midpoint
      const nearby = locs.filter(
        (_, i) => visible[i]
      );

      const centre = midpoint(nearby);

      const candidates = [];

      fLocs.forEach((fruit, i) => {

        if (consumed[i]) return;
        if (!canSee(fruit)) return;
        if (fLevels[i] > ability) return;

        const d = manhattan(centre, fruit) === 0
          ? 0
          : route(N, centre, fruit, terrain).distance + 1;

        candidates.push({
          target: i,
          value: rewards[s.fTypes[i]],
          ability,
          midpointDistance: d
        });
      });

      // Reward first, midpoint distance second
      candidates.sort((a, b) =>
        b.value - a.value ||
        a.midpointDistance - b.midpointDistance ||
        a.target - b.target
      );

      for (const candidate of candidates) {

        const path = route(
          N, pos, fLocs[candidate.target], blocked
        );

        if (Number.isFinite(path.distance)) {
          return {
            ...candidate,
            ...path,
            visible,
            centre
          };
        }
      }

      // Explore if no target exists
      const legal = [1, 2, 3, 4].filter(a => {
        const p = [
          pos[0] + moves[a][0],
          pos[1] + moves[a][1]
        ];

        return p.every(x => x >= 0 && x < N)
          && !blocked.has(id(p, N));
      });

      return {
        target: -1,
        value: 0,
        distance: Infinity,
        ability,
        visible,
        centre,
        action: legal.length
          ? legal[random(legal.length)]
          : 0
      };
    });
  }

  // Pass the random generator in step():
        ? locs.map((_,a)=>TrialPolicy.decide(s,a,random)) : teamOracle(s,blocked,random);

  // Radius wiring in makeEpisode():
  function makeEpisode({
  N, nA, nF, nO, T, steps, seed,
  agentCfg, policy="oracle", radius=5
}) {
    const board={
  N, levels, blocks,
  fLocs, fLevels, fTypes,
  policy, radius, memory:[]
};
  */

  function teamOracle(s,blocked) {
    const {N,locs,levels,blocks,fLocs,fLevels,consumed} = s;
    const ability = levels.reduce((total,level)=>total+level,0);
    // Use shared geometry for ranking. Actual routes also avoid other players.
    const walls = new Set(blocks.map(p=>id(p,N)));
    const terrain = new Set(walls);
    fLocs.forEach((p,i)=>{if (!consumed[i]) terrain.add(id(p,N));});
    const centre = midpoint(locs);
    const candidates = [];
    fLocs.forEach((fruit,i)=>{
      if (consumed[i] || fLevels[i]>ability) return;
      // The virtual midpoint may itself coincide with a fruit or a wall.
      const d = manhattan(centre,fruit)===0 ? 0 : route(N,centre,fruit,terrain).distance+1;
      candidates.push({target:i, value:rewards[s.fTypes[i]], ability, midpointDistance:d});
    });
    candidates.sort((a,b)=>b.value-a.value || a.midpointDistance-b.midpointDistance || a.target-b.target);
    return locs.map(pos=>{
      for(const candidate of candidates){
        const path=route(N,pos,fLocs[candidate.target],blocked);
        if(Number.isFinite(path.distance)) return {...candidate,...path};
      }
      return {target:-1,value:0,distance:Infinity,action:0};
    });
  }

  // Port of original_oracle_policy: team midpoint, team strength and greedy moves.
  function baseline(s, blocked, random) {
    const {N,locs,levels,fLocs,fLevels,consumed} = s;
    const ability = levels.reduce((sum,x)=>sum+x,0);
    const centre = midpoint(locs);
    let target = -1, value = 0, distance = Infinity;
    fLocs.forEach((fruit,i) => {
      if (consumed[i] || fLevels[i]>ability) return;
      const d = manhattan(centre,fruit);
      const points = rewards[s.fTypes[i]];
      if (points>value || (points===value && d<distance)) {
        target=i; value=points; distance=d;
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

  // Private, episode-local observations. Only the collection callback sees payouts.
  const forageRadius=3;
  function forage(s,a) {
    const pos=s.locs[a], radius=forageRadius;
    const sees=([y,x])=>Math.max(Math.abs(y-pos[0]),Math.abs(x-pos[1]))<=radius;
    const m=s.memory[a] ||= {heading:[4,2,3,1][a%4],stats:{},visits:{},wait:0,last:-1,time:0,retry:{}};
    m.time++;
    if(m.wait>=5) m.retry[m.last]=m.time+5;
    const here=id(pos,s.N);
    m.visits[here]=(m.visits[here]||0)+1;
    const blocked=new Set([...s.blocks,...s.locs].filter(sees).map(p=>id(p,s.N)));
    // Bound paths to observed cells, even if a shorter detour exists outside.
    for(let i=-radius;i<=radius;i++) for(const sign of [-1,1]){
      const j=sign*(radius+1);
      for(const p of [[pos[0]+i,pos[1]+j],[pos[0]+j,pos[1]+i]])
        if(p.every(v=>v>=0 && v<s.N)) blocked.add(id(p,s.N));
    }
    const ability=s.locs.reduce((sum,p,i)=>sum+(sees(p)?s.levels[i]:0),0);
    const visible=[];
    s.fLocs.forEach((p,i)=>{
      if(!s.consumed[i] && sees(p)){visible.push(i);blocked.add(id(p,s.N));}
    });
    const candidates=[], excluded=[];
    if(s.audit) s.audit[a]={ability,excluded};
    for(const i of visible){
      if(s.fLevels[i]>ability){excluded.push([i,"needs "+s.fLevels[i]]); continue;}
      if(m.retry[i]>m.time){excluded.push([i,"retry in "+(m.retry[i]-m.time)]); continue;}
      const path=route(s.N,pos,s.fLocs[i],blocked);
      if(Number.isFinite(path.distance)) candidates.push({target:i,...path});
      else excluded.push([i,"no visible path"]);
    }
    const known=Object.entries(m.stats).map(([type,[sum,n]])=>[+type,sum/n,n]);
    const means=new Map(known.map(([t,v])=>[t,v]));
    // Unseen types first. One attempt costs walking distance plus a LOAD.
    const rate=d=>(means.get(s.fTypes[d.target])??Infinity)/(1+d.distance);
    candidates.sort((x,y)=>rate(y)-rate(x)||x.distance-y.distance||x.target-y.target);
    if(candidates.length){
      const choice=candidates[0];
      m.wait=choice.action===5?(choice.target===m.last?m.wait+1:1):0;
      m.last=choice.target;
      if(choice.action!==5) m.heading=choice.action;
      const options=candidates.map(d=>[d.target,d.distance,means.get(s.fTypes[d.target])??null]);
      return {...choice,known,options,mode:options[0][2]===null?"try new type":"points/step"};
    }
    m.wait=0; m.last=-1;
    const order=[1,4,2,3], k=order.indexOf(m.heading);
    const options=[];
    for(const turn of [0,1,3]){
      const action=order[(k+turn)%4], delta=moves[action];
      const p=pos.map((v,i)=>v+delta[i]), cell=id(p,s.N);
      if(p.some(v=>v<0||v>=s.N)||blocked.has(cell)) continue;
      options.push({action,visits:m.visits[cell]||0});
      if(turn===0) break;
    }
    const action=options.sort((x,y)=>x.visits-y.visits)[0]?.action || 0;
    // In a dead end, turn in place first. Never reverse in one tick.
    m.heading=action || order[(k+1)%4];
    return {target:-1,action,known,mode:action?"exploring":"turn in place"};
  }

  function step(s, random = () => 0) {
    const {N,locs,blocks,levels,fLocs,fLevels,consumed} = s;
    const blocked = new Set([...blocks,...locs].map(p => id(p,N)));
    fLocs.forEach((p,i) => { if (!consumed[i]) blocked.add(id(p,N)); });
    // All agents see the same pre-move state.
    const decisions = s.policy==="baseline" ? baseline(s,blocked,random)
      : s.policy==="forager" ? locs.map((_,a)=>forage(s,a))
      : s.policy==="grill" || s.policy==="grillm"
        ? locs.map((_,a)=>TrialPolicy.decide(s,a,random)) : teamOracle(s,blocked);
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
      const type=s.fTypes[i], points=rewards[type];
      reward += points;
      if(s.policy==="forager") locs.forEach((p,a)=>{
        if(decisions[a].action!==5 || manhattan(p,fLocs[i])!==1) return;
        const stats=s.memory[a].stats[type] ||= [0,0];
        stats[0]+=points;
        stats[1]++;
      });
      return true;
    });
    return {locs:next, consumed:collected, decisions, reward};
  }

  function makeEpisode({N,nA,nF,nO=0,T,steps,seed,agentCfg,policy="oracle"}) {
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
    // Keep the previous standard seed layouts when removing the 25 blocks.
    const paired = N===20 && nA===4 && nF===30 && nO===0;
    const blocks=cells.splice(0,paired ? 25 : nO).slice(0,nO);
    const locs=cells.splice(0,nA);
    const fTypes=Array.from({length:nF},()=>random(T));
    const total=levels.reduce((s,v)=>s+v,0);
    const fruit_rewards=fTypes.map(t=>rewards[t]);
    const fLevels=Array.from({length:nF},()=>1+random(agentCfg ? total : Math.min(7,total)));
    const fLocs=[];
    for (let i=0;i<nF;i++) {
      const k=cells.findIndex(p=>fLocs.every(f=>manhattan(p,f)>=3));
      fLocs.push(cells.splice(Math.max(0,k),1)[0]);
    }
    const frames=[{locs,consumed:Array(nF).fill(false),ret:0}];
    const board={N,levels,blocks,fLocs,fLevels,fTypes,policy,memory:[]};
    for (let t=0;t<episodeSteps;t++) {
      const prev=frames[t];
      if(policy==="forager") prev.foragerAudit=[];
      const result=step({...board,locs:prev.locs,consumed:prev.consumed,audit:prev.foragerAudit},random);
      prev.decisions=result.decisions;
      frames.push({locs:result.locs, consumed:result.consumed, ret:prev.ret+result.reward,
        action:result.decisions[0].action, mate_action:result.decisions[1].action});

    }
    return {
      meta:{grid_size:N,n_fruits:nF,fruit_names:["apple","orange","pear","mango","plum"].slice(0,T),action_names:actions},
      episode:{seed,policy,...(policy==="forager"?{radius:forageRadius}:{}),steps:frames.length-1,fruit_rewards,max_reward:fruit_rewards.reduce((s,v)=>s+v,0),
        agent_levels:levels,blocks,fruit_locs:fLocs,fruit_types:fTypes,fruit_levels:fLevels,frames}
    };
  }
  return {step,makeEpisode,rewards,episodeSteps};
})();
if (typeof module !== "undefined") module.exports = LBF;
