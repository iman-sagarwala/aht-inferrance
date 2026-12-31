"""Run from repo root. Compare independent JS and Python/JAX episodes."""
import sys, json, subprocess
sys.path.insert(0,"scripts")
from lbf_sim import simulate

js = """
const fs=require('fs');
const code=['weights','trial','oracle'].map(n=>fs.readFileSync('docs/'+n+'.js','utf8')).join('\\n');
eval(code+';console.log(JSON.stringify(LBF.makeEpisode('+process.argv[1]+').episode))');
"""
seeds = range(10) if "--ten" in sys.argv else range(1)
standard = [dict(N=20,nA=4,nF=30,T=5,nO=0,steps=100,seed=seed) for seed in seeds]
for config in (*standard,
               dict(N=8,nA=2,nF=5,T=5,nO=6,steps=30,seed=0),
               dict(N=7,nA=4,nF=7,T=4,nO=3,steps=150,seed=47,agentCfg=[dict(level=i) for i in (1,2,3,3)]),
               dict(N=5,nA=3,nF=2,T=2,nO=0,steps=12,seed=8)):
    query={field:[str(config[k])] for field,k in
           zip(["grid","agents","fruits","types","obst","steps","seed"],
               ["N","nA","nF","T","nO","steps","seed"])}
    if "agentCfg" in config:
        query["levels"]=[",".join(str(a["level"]) for a in config["agentCfg"])]
    data=simulate(query,compare=True)
    runs=[data["episode"],*data["comparisons"]]
    assert [ep["policy"] for ep in runs]==["grill","grillm","baseline","forager","dispatch"]
    for py in runs:
        assert py["steps"] == 100 and len(py["frames"]) == 101
        policy=py["policy"]
        q=dict(config,policy=policy)
        print("Comparing",q)
        js_ep=json.loads(subprocess.check_output(["node","-e",js,json.dumps(q)]))
        for key in ("agent_levels","fruit_locs","fruit_types","fruit_levels","fruit_rewards","max_reward","blocks","steps"):
            assert js_ep[key]==py[key],(key,js_ep[key],py[key])
        for i,frame in enumerate(py["frames"]):
            for k in ("locs","consumed","ret"):
                assert frame[k]==js_ep["frames"][i][k],(i,k,frame,js_ep["frames"][i])
            if policy in ("forager","dispatch") and "decisions" in frame:
                assert frame["decisions"] == js_ep["frames"][i]["decisions"]
            if i:
                actions=[d["action"] for d in js_ep["frames"][i-1]["decisions"]]
                assert frame["actions"]==actions,(i,frame["actions"],actions)
        print("PASS",policy,config["seed"],frame["ret"])

# Previously both agents idled, then split when only the strength rule changed.
from lbf_comparison import initial_board, runner, LBFEnvParams, jnp
_, orchard = initial_board(8, 2, 2, 4, 3, 0)
orchard = orchard.replace(
    agent_locs=jnp.array([[4,6],[5,5]]), agent_levels=jnp.array([2,1]),
    blocks=jnp.array([[3,1],[4,2],[5,3],[7,5]]),
    fruit_types=jnp.array([1,1]), fruit_locs=jnp.array([[4,3],[6,1]]), fruit_levels=jnp.array([3,3]))
tick = runner(8,2,2,3,"oracle")
params = LBFEnvParams(team_reward=True,move_penalty=0.,load_penalty=0.)
collected = []
for t in range(1,21):
    orchard, _, _, reward, done = tick(orchard,None,jnp.zeros(2),params)
    if reward:
        collected.append((t,int(reward)))
    if done:
        break
assert collected == [(8,2),(17,2)], collected
print("PASS midpoint orchard",collected)

from src.environments.lbf.lbf import make
env, defaults = make()
assert env.n_fruit_types == 5
for fruit,points in enumerate((1,2,3,4,6)):
    for level in (1,6):
        assert int(env.compute_reward(0,fruit,level)) == points
import jax
obs, initial = env.reset_env(jax.random.PRNGKey(7),defaults)
assert obs.shape == env.observation_space(defaults).shape
assert int(initial.max_available_reward)==sum((1,2,3,4,6)[t] for t in initial.fruit_types.tolist())
print("PASS five-type default environment")
