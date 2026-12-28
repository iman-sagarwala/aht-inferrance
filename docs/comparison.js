"use strict";
const policyLabels = {grill:"GRILL", grillm:"GRILL-M", grillm_astar:"GRILL-M + A*", oracle:"Oracle A*", baseline:"Original Oracle"};

function comparisonPlayer(icons) {
  const $ = id => document.getElementById(id);
  let f=0, liveFrame=0, end=0, timer=null, recording=false, episodes=[], meta, colour;
  const boardHost=$("boards");
  const panels=Array.from({length:4},(_,i)=>{
    const panel=document.createElement("article");
    panel.innerHTML=`<header><strong></strong><span></span></header>
      <canvas></canvas><div class="totals"></div><div class="choices"></div>`;
    const canvas=panel.querySelector("canvas");
    canvas.id=i ? "board-"+i : "board";
    if (!i) panel.querySelector(".choices").id="decisions";
    boardHost.append(panel);
    return panel;
  });

  function render(panel,ep) {
    panel.hidden=!ep;
    if (!ep) return;
    const frame=ep.frames[Math.min(f,ep.steps)];
    const canvas=panel.querySelector("canvas"), c=canvas.getContext("2d");
    const n=meta.grid_size, size=Math.max(28,Math.floor(850/n)), side=size*n;
    if(canvas.width!==side || canvas.height!==side) canvas.width=canvas.height=side;
    c.setTransform(size/100,0,0,size/100,0,0);
    c.fillStyle="#fff"; c.fillRect(0,0,n*100,n*100);
    /* Archived visibility rings and matching agent badge.
    // Older recordings used global vision and have no per-agent visibility mask.
    const localVision = ep.policy==="oracle" && ep.frames[0].decisions?.[0]?.visible;
    const tint = i => `hsl(${(204+i*137.5)%360},78%,41%)`;
    if (localVision) {
      const r = (ep.radius ?? 5)*100;
      c.save();
      frame.locs.forEach(([y,x],i)=>{
        const cx=x*100+50, cy=y*100+50;
        c.fillStyle=c.strokeStyle=tint(i);
        // Include the diagonal corners covered by the policy's Chebyshev test.
        c.globalAlpha=Math.min(.09, .5/frame.locs.length);
        c.fillRect(cx-r-50,cy-r-50,2*r+100,2*r+100);
        c.beginPath();
        c.arc(cx,cy,r,0,2*Math.PI);
        c.fill();
        c.globalAlpha=.85;
        c.lineWidth=4;
        c.stroke();
      });
      c.restore();
    }

        c.fillStyle=localVision?tint(agent):"#075e60"; c.fillRect(l+1,t+1,36,28);
    */

    c.strokeStyle="#ced7dc"; c.lineWidth=2;
    c.beginPath();
    for(let i=0;i<=n;i++){
      c.moveTo(i*100,0); c.lineTo(i*100,n*100);
      c.moveTo(0,i*100); c.lineTo(n*100,i*100);
    }
    c.stroke();
    c.fillStyle=colour||$("blockc").value;
    for(const [y,x] of ep.blocks||[]) c.fillRect(x*100+4,y*100+4,92,92);
    function piece([y,x],image,level,agent,points) {
      const l=x*100,t=y*100;
      c.drawImage(image,l+4,t+4,92,92);
      c.textBaseline="middle"; c.textAlign="center"; c.font="bold 32px sans-serif";
      c.beginPath(); c.arc(l+76,t+75,22,0,2*Math.PI); c.fillStyle="white"; c.fill();
      c.fillStyle="#122b36"; c.fillText(level,l+76,t+77);
      if(points!==undefined){
        c.fillStyle="#184e39"; c.fillRect(l+1,t+1,48,29);
        c.font="bold 23px sans-serif"; c.fillStyle="#fff"; c.fillText("+"+points,l+25,t+16);
      }
      if(agent!==undefined){
        c.fillStyle="#075e60"; c.fillRect(l+1,t+1,36,28);
        c.font="bold 23px sans-serif"; c.fillStyle="#fff"; c.fillText(agent,l+19,t+16);
      }
    }
    ep.fruit_locs.forEach((p,i)=>{if(!frame.consumed[i]) piece(p,icons[meta.fruit_names[ep.fruit_types[i]]],ep.fruit_levels[i],undefined,ep.fruit_rewards?.[i]);});
    frame.locs.forEach((p,i)=>piece(p,icons.agent,ep.agent_levels[i],i));
    panel.querySelector("strong").textContent=policyLabels[ep.policy]||ep.policy;
    panel.querySelector("header span").textContent="Reward "+frame.ret+" / "+ep.max_reward;
    panel.querySelector(".totals").textContent=frame.consumed.filter(Boolean).length+" of "+meta.n_fruits+
      " collected · "+(f>=ep.steps?"Finished at step "+ep.steps:"Step "+f);
    panel.querySelector(".choices").textContent=frame.decisions ? frame.decisions.map((d,i)=>{
      const action=meta.action_names[d.action];
      if (d.target<0) return "Agent "+i+" · "+action+(ep.policy.startsWith("grill")?" · idle":" · no target");
      let extra=d.pathSteps===undefined?"":d.pathSteps===null?" ? blocked":" ? A* "+d.pathSteps+" steps";
      if(d.ability!==undefined) extra=" · ability "+d.ability+(ep.policy==="oracle"?" · A* ":" · midpoint ")+d.distance;
      const t=d.target, points=ep.fruit_rewards?.[t] ?? ep.fruit_levels[t];
      return "Agent "+i+" · "+action+" → "+meta.fruit_names[ep.fruit_types[t]]+
        " ["+ep.fruit_locs[t].join(", ")+"] · +"+points+" pts · needs "+ep.fruit_levels[t]+extra;
    }).join("\n") : "Episode complete";
  }

  function draw() {
    if(!episodes.length) return;
    panels.forEach((panel,i)=>render(panel,episodes[i]));
    if(!recording) liveFrame=f;
    $("scrub").value=f;
    $("r-step").textContent=f+" / "+end;
    $("back").disabled=$("first").disabled=!f;
    $("fwd").disabled=f===end;
    $("play").textContent=timer?"Pause":f===end?"Replay":"Play";
  }
  function stop() {clearInterval(timer); timer=null;}
  function go(t) {f=Math.max(0,Math.min(t,end)); draw();}
  function play() {
    if(timer){stop();draw();return;}
    if(f===end) f=0;
    timer=setInterval(()=>{if(f+1>=end) stop();go(f+1);},350);
    draw();
  }
  function show(data,frame,replay,title) {
    stop();
    recording=replay; colour=replay?data.colour:null;
    meta=data.meta; episodes=[data.episode,...(data.comparisons||[])];
    const legend=$("points");
    legend.replaceChildren();
    if(data.episode.fruit_rewards){
      meta.fruit_names.forEach((name,i)=>{
        const item=document.createElement("span"), icon=icons[name].cloneNode();
        icon.alt="";
        item.append(icon,name+" +"+LBF.rewards[i]);
        legend.append(item);
      });
      const help=document.createElement("small");
      help.textContent="Green = points · White = strength";
      legend.append(help);
    } else legend.textContent="Legacy recording · points equal fruit level";
    end=Math.max(...episodes.map(ep=>ep.steps));
    $("watching").hidden=!replay;
    $("recording").textContent=replay?"Replay · "+title+" · "+policyLabels[data.episode.policy]+" · seed "+data.episode.seed:"";
    $("scrub").max=end;
    $("play").disabled=$("scrub").disabled=false;
    f=frame;
    if(replay) play(); else draw();
  }
  const library=createRunLibrary($("runs"), show);
  $("resume").onclick=library.resume;
  function load(cfg) {
    const data=LBF.makeEpisode(cfg);
    data.comparisons=["grillm","oracle","grillm_astar"].map(policy=>LBF.makeEpisode({...cfg,policy}).episode);
    library.live(data,()=>liveFrame);
    show(data,0,false);
  }
  return {load,stop,draw,play,go, get frame(){return f;}};
}
