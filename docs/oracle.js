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

  // Balanced bidirectional A* to one specific loading cell. The two
  // potentials cancel at a meeting cell, so the sum of the minimum keys
  // bounds the remaining alternatives. Keys are doubled to avoid fractions.
  function biPath(n,start,goal,blocked) {
    const size=n*n, source=id(start,n), dest=id(goal,n);
    if(source===dest) return {distance:0,action:5};
    if(blocked.has(dest)) return null;
    const cost=[new Map(),new Map()], queues=[[],[]], first=new Map();
    let distance=Infinity, action=0;
    function put(side,cell,g) {
      const y=Math.floor(cell/n), x=cell%n;
      const h=Math.abs(y-goal[0])+Math.abs(x-goal[1])-Math.abs(y-start[0])-Math.abs(x-start[1]);
      const key=2*g+(side?-h:h), priority=key*size+cell;
      const q=queues[side];
      let lo=0,hi=q.length;
      while(lo<hi) {
        const mid=(lo+hi)>>1;
        if(q[mid].priority>priority) lo=mid+1; else hi=mid;
      }
      q.splice(lo,0,{cell,g,key,priority});
      cost[side].set(cell,g);
    }
    put(0,source,0);
    put(1,dest,0);
    let side=0;
    while(queues[0].length && queues[1].length) {
      if(queues[0].at(-1).key+queues[1].at(-1).key>=2*distance) break;
      const {cell,g}=queues[side].pop();
      if(cost[side].get(cell)!==g) continue;
      const r=Math.floor(cell/n), c=cell%n;
      for(let a=1;a<=4;a++) {
        const y=r+moves[a][0],x=c+moves[a][1],next=y*n+x;
        if(x<0||x>=n||y<0||y>=n||blocked.has(next)||cost[side].get(next)<=g+1) continue;
        if(!side) first.set(next,g?first.get(cell):a);
        put(side,next,g+1);
        const other=cost[1-side].get(next);
        if(other!==undefined && g+1+other<distance) {
          distance=g+1+other;
          action=first.get(next);
        }
      }
      side=1-side;
    }
    return Number.isFinite(distance)?{distance,action}:null;
  }

  // Search visible cardinal loading cells in the same order as Python.
  function loadingPath(n,start,fruit,blocked) {
    if(manhattan(start,fruit)===1) return {distance:0,action:5};
    let best=null;
    for(const [dy,dx] of moves.slice(1,5)) {
      const cell=[fruit[0]+dy,fruit[1]+dx];
      if(cell.some(v=>v<0||v>=n) || (best && manhattan(start,cell)>=best.distance)) continue;
      const path=biPath(n,start,cell,blocked);
      if(path && (!best || path.distance<best.distance)) best=path;
    }
    return best;
  }

  function dispatch(s,blocked) {
    const {N,locs,levels,fLocs,fLevels,fTypes,consumed}=s;
    const out=locs.map(()=>({target:-1,action:0}));
    const available=new Set(locs.map((_,i)=>i)), reserved=new Set(), nextCells=new Set();
    const paths=locs.map(()=>new Map());
    const tasks=[];
    fLocs.forEach(([r,c],i)=>{
      if(consumed[i]) return;
      const sides=[];
      for(const [dy,dx] of moves.slice(1,5)) {
        const y=r+dy,x=c+dx;
        if(y>=0&&y<N&&x>=0&&x<N) sides.push([y,x]);
      }
      tasks.push({i,sides,value:rewards[fTypes[i]]});
    });
    tasks.sort((a,b)=>b.value-a.value || a.i-b.i);
    // Reconsider every unclaimed fruit after committing each team. Never
    // count one robot twice or assign two loaders to the same square.
    while(available.size) {
      let best=null;
      for(const {i,sides,value} of tasks) {
        if(best && value<best.value) break;
        const need=fLevels[i], agents=[...available];
        const limit=best?best.eta-1:(s.remaining ?? episodeSteps)-1;
        const options=agents.map(a=>{
          const choices=[];
          for(const p of sides) {
            const cell=id(p,N);
            if(reserved.has(cell)||manhattan(locs[a],p)>limit) continue;
            if(!paths[a].has(cell)) paths[a].set(cell,biPath(N,locs[a],p,blocked));
            const path=paths[a].get(cell);
            if(!path || path.distance>limit) continue;
            choices.push({a,cell,...path});
          }
          return choices.sort((u,v)=>u.distance-v.distance||u.cell-v.cell);
        });
        const team=[], used=new Set();
        function search(k,ability,walk,total) {
          if(best && walk+1>best.eta) return;
          if(ability>=need) {
            if(team.some(t=>ability-levels[t.a]>=need)) return;
            const eta=walk+1;
            if(!best || eta<best.eta || (eta===best.eta &&
              (team.length<best.team.length || (team.length===best.team.length && total<best.total)))) {
              best={i,value,eta,ability,total,team:team.slice()};
            }
            return;
          }
          if(team.length===sides.length) return;
          for(let j=k;j<agents.length;j++) for(const t of options[j]) {
            if(used.has(t.cell)) continue;
            team.push(t); used.add(t.cell);
            search(j+1,ability+levels[t.a],Math.max(walk,t.distance),total+t.distance);
            used.delete(t.cell); team.pop();
          }
        }
        search(0,0,0,0);
      }
      if(!best) break;
      const {i,eta,ability,team}=best;
      for(const {a,cell,distance,action} of team) {
        available.delete(a);
        reserved.add(cell);
        const [dy,dx]=moves[action], dest=id(locs[a],N)+dy*N+dx;
        // Wait for synchronized loading or yield a contested first step.
        const wait=distance===0 ? eta>1 : nextCells.has(dest);
        if(!wait) nextCells.add(dest);
        out[a]={target:i,action:wait?0:action,ability,eta,distance,cell};
      }
      tasks.splice(tasks.findIndex(t=>t.i===i),1);
    }
    return out;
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
  const forageRadius=3, defaultSupportRadius=3;
  function forage(s,a) {
    const pos=s.locs[a], radius=s.fullVisibility===false ? forageRadius : s.N-1;
    const sees=([y,x])=>Math.max(Math.abs(y-pos[0]),Math.abs(x-pos[1]))<=radius;
    const m=s.memory[a] ||= {heading:[4,2,3,1][a%4],stats:{},visits:{},wait:0,last:-1,time:0,retry:{}};
    m.time++;
    if(m.wait>=5) m.retry[m.last]=m.time+5;
    const here=id(pos,s.N);
    m.visits[here]=(m.visits[here]||0)+1;
    const blocked=new Set([...s.blocks,...s.locs].filter(sees).map(p=>id(p,s.N)));
    // Bound paths to observed cells, even if a shorter detour exists outside.
    if(radius<s.N-1) for(let i=-radius;i<=radius;i++) for(const sign of [-1,1]){
      const j=sign*(radius+1);
      for(const p of [[pos[0]+i,pos[1]+j],[pos[0]+j,pos[1]+i]])
        if(p.every(v=>v>=0 && v<s.N)) blocked.add(id(p,s.N));
    }
    const supportRadius=s.supportRadius ?? defaultSupportRadius;
    const ability=s.locs.reduce((sum,[y,x],i)=>
      sum+(Math.max(Math.abs(y-pos[0]),Math.abs(x-pos[1]))<=supportRadius?s.levels[i]:0),0);
    const visible=[];
    s.fLocs.forEach((p,i)=>{
      if(!s.consumed[i] && sees(p)){visible.push(i);blocked.add(id(p,s.N));}
    });
    const candidates=[], excluded=[];
    if(s.audit) s.audit[a]={ability,supportRadius,excluded};
    for(const i of visible){
      if(s.fLevels[i]>ability){excluded.push([i,"needs "+s.fLevels[i]]); continue;}
      if(m.retry[i]>m.time){excluded.push([i,"retry in "+(m.retry[i]-m.time)]); continue;}
      const path=loadingPath(s.N,pos,s.fLocs[i],blocked);
      if(path) candidates.push({target:i,...path});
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
    const decisions = s.policy==="dispatch" ? dispatch(s,blocked)
      : s.policy==="baseline" ? baseline(s,blocked,random)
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

  function makeEpisode({N,nA,nF,nO=0,T,steps,seed,agentCfg,policy="oracle",fullVisibility=true,supportRadius=defaultSupportRadius}) {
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
    const board={N,levels,blocks,fLocs,fLevels,fTypes,policy,fullVisibility,supportRadius,memory:[]};
    for (let t=0;t<episodeSteps;t++) {
      const prev=frames[t];
      if(policy==="forager") prev.foragerAudit=[];
      const result=step({...board,remaining:episodeSteps-t,locs:prev.locs,consumed:prev.consumed,audit:prev.foragerAudit},random);
      prev.decisions=result.decisions;
      frames.push({locs:result.locs, consumed:result.consumed, ret:prev.ret+result.reward,
        action:result.decisions[0].action, mate_action:result.decisions[1].action});

    }
    return {
      meta:{grid_size:N,n_fruits:nF,fruit_names:["apple","orange","pear","mango","plum"].slice(0,T),action_names:actions},
      episode:{seed,policy,...(policy==="forager"?{radius:fullVisibility?N-1:forageRadius,fullVisibility,supportRadius}:{}),steps:frames.length-1,fruit_rewards,max_reward:fruit_rewards.reduce((s,v)=>s+v,0),
        agent_levels:levels,blocks,fruit_locs:fLocs,fruit_types:fTypes,fruit_levels:fLevels,frames}
    };
  }
  return {step,makeEpisode,rewards,episodeSteps,biPath};
})();
if (typeof module !== "undefined") module.exports = LBF;
