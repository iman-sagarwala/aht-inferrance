"""Seed-compatible LBF comparison runner, using the real JAX environment transition."""
from functools import lru_cache
from lbf_dispatch import dispatch
from lbf_forager import Forager, distance
from pathlib import Path
import json
import jax
import jax.numpy as jnp
from lbf_policy import predict, actions_for
from src.environments.lbf.lbf import LBFEnv, LBFEnvState, LBFEnvParams, Action, FRUIT_REWARDS, MIN_EPISODE_STEPS


class Random:
    """Mulberry32, matching docs/oracle.js, including the order of draws."""
    def __init__(self, seed):
        self.seed = seed

    def __call__(self, n):
        mask = 0xffffffff
        self.seed = a = (self.seed + 0x6D2B79F5) & mask
        t = ((a ^ (a >> 15)) * (a | 1)) & mask
        t ^= (t + (t ^ (t >> 7)) * (t | 61)) & mask
        return int(((t ^ (t >> 14)) / (1 << 32)) * n)


def initial_board(N, nA, nF, nO, T, seed, agentCfg=None, **unused):
    rng = Random(seed)
    levels = [a["level"] for a in agentCfg] if agentCfg else [1+rng(4) for _ in range(nA)]
    cells = [divmod(i, N) for i in range(N*N)]
    for i in range(len(cells)-1, 0, -1):
        j = rng(i+1)
        cells[i], cells[j] = cells[j], cells[i]
    # Match the previous standard seeds while leaving former block cells open.
    offset = 25 if (N, nA, nF, nO) == (20, 4, 30, 0) else nO
    blocks, locs, cells = cells[:nO], cells[offset:offset+nA], cells[offset+nA:]
    types = [rng(T) for _ in range(nF)]
    maximum = sum(levels) if agentCfg else min(7, sum(levels))
    fruit_levels = [1+rng(maximum) for _ in range(nF)]
    fruits = []
    for _ in range(nF):
        k = next((i for i, (r,c) in enumerate(cells)
                  if all(abs(r-y)+abs(c-x)>=3 for y,x in fruits)), 0)
        fruits.append(cells.pop(k))
    return rng, LBFEnvState(
        time=jnp.int32(0), agent_locs=jnp.array(locs), agent_levels=jnp.array(levels),
        agent_types=jnp.zeros(nA,dtype=int), agent_features=jnp.zeros((nA,T)),
        fruit_locs=jnp.array(fruits), fruit_levels=jnp.array(fruit_levels),
        fruit_types=jnp.array(types), fruit_consumed=jnp.zeros(nF,dtype=bool),
        goals_attempted=jnp.zeros((nA,nF),dtype=int),
        max_available_reward=float(sum(FRUIT_REWARDS[t] for t in types)),
        blocks=jnp.array(blocks,dtype=int).reshape(-1,2))


@lru_cache
def weights():
    js = (Path(__file__).resolve().parents[1]/"docs"/"weights.js").read_text()
    return {k: {"params":jax.tree_util.tree_map(jnp.asarray, v, is_leaf=lambda x:isinstance(x,list))}
            for k,v in json.loads(js.split(" = ",1)[1].strip().rstrip(";")).items()}


@lru_cache(maxsize=12)
def runner(N, nA, nF, T, policy):
    env = LBFEnv(N,nA,nF,T,9,include_agent_features=False)
    if policy in ("forager","dispatch"):
        return jax.jit(lambda state, actions, params:
                       env.step_env(jax.random.PRNGKey(0), state, actions, params)[1:4])
    ids = jnp.arange(nA)
    key = jax.random.PRNGKey(0)

    def learned(state, memory, draws):
        w = weights()
        logits, (h,c), _ = predict(w, policy, state, memory)
        probs = jax.nn.softmax(logits)
        goals = jnp.minimum((jnp.cumsum(probs,axis=1)<=draws[:,None]).sum(-1), nF)
        actions = actions_for(w["controller"], state, goals)
        return actions,(h,c,actions)

    if policy in ("grill","grillm"):
        weights()  # load concrete arrays before tracing

    @jax.jit
    def tick(state, memory, draws, params):
        if policy=="baseline":
            actions = jax.vmap(lambda i: env.original_oracle_policy(
                key,state,i,(draws[i]>=0.5).astype(int)))(ids)
        elif policy=="oracle":
            actions = jax.vmap(lambda i: env.oracle_policy(key,state,i))(ids)
        else:
            actions,memory = learned(state,memory,draws)
        _,state,reward,done,_ = env.step_env(key,state,actions,params)
        return state,memory,actions,reward,done
    return tick


def episode(N,nA,nF,nO,T,steps,seed,policy="grill",agentCfg=None):
    if policy not in ("grill","grillm","oracle","baseline","forager","dispatch"):
        raise ValueError("Unknown comparison policy")
    rng,s = initial_board(N,nA,nF,nO,T,seed,agentCfg)
    tick = runner(N,nA,nF,T,policy)
    steps = MIN_EPISODE_STEPS  # Fixed comparison horizon, including legacy requests.
    params = LBFEnvParams(max_steps_in_episode=steps,team_reward=True,move_penalty=0.,load_penalty=0.)
    memory = (jnp.zeros((nA,64)),jnp.zeros((nA,64)),jnp.zeros(nA,dtype=int))
    total = 0
    def snap():
        return dict(locs=s.agent_locs.tolist(),consumed=s.fruit_consumed.tolist(),ret=total)
    frames = [snap()]
    if policy in ("forager","dispatch"):
        if policy == "forager":
            bots = [Forager(i) for i in range(nA)]
        fruits = list(map(tuple, s.fruit_locs.tolist()))
        blocks = list(map(tuple, s.blocks.tolist()))
        levels, types, needs = s.agent_levels.tolist(), s.fruit_types.tolist(), s.fruit_levels.tolist()
    for turn in range(steps):
        draws = jnp.asarray([rng(2**32)/2**32 for _ in range(nA)])
        if policy == "dispatch":
            locs = list(map(tuple, frames[-1]["locs"]))
            choices = dispatch(N, locs, levels, blocks, fruits, [FRUIT_REWARDS[t] for t in types],
                               needs, frames[-1]["consumed"], steps-turn)
            frames[-1]["decisions"] = choices
            actions = jnp.array([d["action"] for d in choices])
            s, reward, done = tick(s, actions, params)
        elif policy == "forager":
            locs = list(map(tuple, frames[-1]["locs"]))
            before = frames[-1]["consumed"]
            choices = [bot.decide(N, locs, levels, blocks, fruits, types, needs, before)
                       for bot in bots]
            frames[-1]["decisions"] = choices
            actions = jnp.array([d["action"] for d in choices])
            s, reward, done = tick(s, actions, params)
            for i, collected in enumerate(s.fruit_consumed.tolist()):
                if collected and not before[i]:
                    for bot, p, d in zip(bots, locs, choices):
                        if d["action"] == 5 and distance(p, fruits[i]) == 1:
                            bot.observe(types[i], FRUIT_REWARDS[types[i]])
        else:
            s,memory,actions,reward,done = tick(s,memory,draws,params)
        total += int(reward)
        frames.append(dict(snap(),action=int(actions[0]),mate_action=int(actions[1]),
                           actions=actions.tolist()))
        if bool(done):
            break
    return dict(meta=dict(grid_size=N,n_fruits=nF,fruit_names=["apple","orange","pear","mango","plum"][:T],
                          action_names=[a.name.capitalize() for a in Action]),
                episode=dict(**({"radius": N-1 if Forager.radius is None else Forager.radius,
                                "fullVisibility": Forager.radius is None,
                                "supportRadius": Forager.support_radius} if policy == "forager" else {}),
                             seed=seed,steps=len(frames)-1,policy=policy,frames=frames,
                             max_reward=float(s.max_available_reward),
                             fruit_rewards=[FRUIT_REWARDS[t] for t in s.fruit_types.tolist()],
                             **{k:getattr(s,k).tolist() for k in
                                ("agent_levels","blocks","fruit_locs","fruit_levels","fruit_types")}))
