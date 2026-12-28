"use strict";

// Store full frames separately so listing runs never has to load every replay.
function createRunLibrary(host, show) {
  host.innerHTML = `
    <style>
      #runs {margin:14px 0; border:1px solid #cedbd7; padding:14px; border-radius:10px; background:#f7faf9}
      #runs form, #runs header, #runs article {display:flex; align-items:center; gap:8px; flex-wrap:wrap}
      #runs header {justify-content:space-between}
      #runs input {flex:1; min-width:110px; padding:8px; border:1px solid #b6c9c5; border-radius:5px; font:inherit}
      #runs form {margin:10px 0}
      #runs small {display:block; color:#4b635f; font-size:13px}
      #runs article {padding:10px 0; border-top:1px solid #d5e2de}
      #runs article div {flex:1; min-width:130px; overflow-wrap:anywhere}
      #runs button {font-size:14px; padding:6px 10px}
      #runs button.watch {color:white; background:#126657; border-color:#126657}
      #runs .library {max-height:270px; overflow:auto}
      #runs [role=status] {font-size:14px; margin:6px 0; overflow-wrap:anywhere}
      #runs article.active {border-left:3px solid #126657; padding-left:8px}
    </style>
    <header><strong>Saved runs <span></span></strong><small>Stored in this browser on this site</small></header>
    <form><input aria-label="Run name" placeholder="Run name (optional)" maxlength="80">
    <button class="watch" disabled>Save full run</button></form>
    <div role="status"></div>
    <div class="library"></div>`;
  const el = selector => host.querySelector(selector);
  const form = el("form"), name = el("input"), list = el(".library"), status = el("[role=status]");
  let current, currentFrame, active, busy = false, db;
  const label = ep => policyLabels[ep.policy];
  function controls() {
    for (const b of list.querySelectorAll(".watch")) b.disabled = !current;
    form.style.display = active ? "none" : "flex";
    el("form button").disabled = !current || busy || !db;
    for (const row of list.children) row.classList.toggle("active", row.dataset.id === String(active));
  }
  function live(data, frame) {
    current = data;
    currentFrame = frame;
    active = null;
    if (db) status.textContent = "";
    controls();
  }
  function transaction(mode, operation) {
    return new Promise((resolve, reject) => {
      const tx = db.transaction(["runs","frames"], mode);
      const req = operation(tx.objectStore("runs"), tx.objectStore("frames"));
      tx.oncomplete = () => resolve(req.result);
      tx.onabort = () => reject(tx.error);
    });
  }
  async function execute(fn) {
    if (busy) return;
    busy = true;
    controls();
    try { await fn(); }
    catch (error) {
      status.textContent = error?.name === "QuotaExceededError"
        ? "Storage full. Delete an old recording and try again."
        : "Could not access saved runs. Check browser storage permissions and reload.";
    } finally { busy = false; controls(); }
  }
  function button(text, action) {
    const b = document.createElement("button");
    b.textContent = text;
    b.onclick = () => execute(action);
    return b;
  }
  async function refresh() {
    const rows = await transaction("readonly", runs => runs.getAll());
    el("header span").textContent = "· " + rows.length;
    list.replaceChildren();
    for (const run of rows.reverse()) {
      const row = document.createElement("article");
      row.dataset.id = run.id;
      const info = document.createElement("div"), title = document.createElement("strong");
      title.textContent = run.title;
      const details = document.createElement("small");
      details.textContent = run.summary;
      info.append(title, details);
      const watch = button("Watch", async () => {
        const data = await transaction("readonly", (_,frames) => frames.get(run.id));
        if (!data) { await refresh(); status.textContent = "Recording no longer available."; return; }
        active = run.id;
        show(data, 0, true, run.title);
      });
      watch.disabled = !current;
      watch.className = "watch";
      const remove = button("Delete", async () => {
        if (!confirm('Delete saved run “' + run.title + '”?')) return;
        await transaction("readwrite", (runs,frames) => {
          frames.delete(run.id);
          return runs.delete(run.id);
        });
        if (active === run.id) resume();
        await refresh();
        status.textContent = "Recording deleted.";
      });
      row.append(info,watch,remove);
      list.append(row);
    }
  }
  function resume() {
    active = null;
    show(current, currentFrame(), false);
    controls();
  }
  form.onsubmit = event => {
    event.preventDefault();
    if (!current || active || !db) return;
    execute(async () => {
      const data = {...current, colour:document.getElementById("blockc").value};
      const ep = data.episode;
      const title = name.value.trim() || label(ep) + " · " + new Date().toLocaleString();
      const summary = [data.comparisons ? label(ep) + " / GRILL-M / A*" : label(ep), "seed " + ep.seed, ep.agent_levels.length + " agents",
        "Rewards " + [ep,...(data.comparisons||[])].map(e=>e.frames[e.steps].ret).join(" / ")].join(" · ");
      await transaction("readwrite", (runs,frames) => {
        const req = runs.add({title,summary});
        req.onsuccess = () => frames.add(data, req.result);
        return req;
      });
      name.value = "";
      await refresh();
      list.scrollTop = 0;
      status.textContent = "Saved “" + title + "”";
    });
  };
  execute(async () => {
    db = await new Promise((resolve,reject) => {
      const req = indexedDB.open("lbf-recordings-v1",1);
      req.onupgradeneeded = () => {
        req.result.createObjectStore("runs",{keyPath:"id",autoIncrement:true});
        req.result.createObjectStore("frames");
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
    await refresh();
  });
  window.addEventListener("focus", () => { if (db) execute(refresh); });
  return { live, resume };
}
