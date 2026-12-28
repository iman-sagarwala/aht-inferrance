"""Seed-compatible LBF comparison runner, using the real JAX environment transition."""
from functools import lru_cache
from pathlib import Path
import json
import jax
import jax.numpy as jnp
from flax import linen as nn
from rejax.networks import DiscretePolicy
from src.algos.models import LSTMEncoder
from src.environments.lbf.lbf import LBFEnv, LBFEnvState, LBFEnvParams, Action, FRUIT_REWARDS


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
    blocks, locs, cells = cells[:nO], cells[nO:nO+nA], cells[nO+nA:]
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
    actor = DiscretePolicy(6,(64,64),nn.swish)
    low = DiscretePolicy(6,(32,32),nn.swish)
    encoder = LSTMEncoder(output_size=10)
    ids = jnp.arange(nA)
    key = jax.random.PRNGKey(0)

    def learned(state, memory, draws):
        w = weights()
        h, c, prev = memory
        pos = state.agent_locs
        d = jnp.abs(pos[:,None]-state.fruit_locs).sum(-1)
        if nF>5:
            slots = jnp.argsort(d + 1000*state.fruit_consumed,axis=1)[:,:5]
        else:
            slots = jnp.tile(jnp.arange(5),(nA,1))
        fruit = jnp.concatenate([state.fruit_locs,state.fruit_levels[:,None],
                                 jax.nn.one_hot(state.fruit_types,5)],axis=1)
        mask = (slots<nF) & ~state.fruit_consumed[slots]
        fruit_obs = jnp.where(mask[:,:,None],fruit[slots],-1).reshape(nA,40)
        mate = jnp.argmin(jnp.abs(pos[:,None]-pos).sum(-1)+1000*jnp.eye(nA),axis=1)
        own = jnp.column_stack((pos,state.agent_levels))
        obs = jnp.concatenate([fruit_obs,own,own[mate]],axis=1)
        model = "grillm" if policy=="grillm_astar" else policy
        if model=="grillm":
            x = jnp.concatenate([obs,jax.nn.one_hot(prev,6)],axis=1)
            (c,h),z = encoder.apply(w["encoder"],(c,h),(x[:,None],jnp.zeros((nA,1),bool)))
            obs = jnp.concatenate([obs,z[:,0]],axis=1)
        dist = actor.apply(w[model],obs,method="_action_dist")
        logits = dist.logits.at[:,:5].set(jnp.where(mask,dist.logits[:,:5],-jnp.inf))
        probs = jax.nn.softmax(logits)
        goal = jnp.minimum((jnp.cumsum(probs,axis=1)<=draws[:,None]).sum(-1),5)
        target = slots[ids,jnp.minimum(goal,4)]
        if policy=="grillm_astar":
            routes = jax.vmap(lambda start, fruit: env._astar_to_fruit(
                start, fruit, state)[1])(pos, state.fruit_locs[target])
            actions = jnp.where(goal==5, Action.NONE.value, routes)
            return actions,(h,c,actions)
        delta = state.fruit_locs[target]-pos
        x = jnp.concatenate([jnp.sign(delta),jnp.abs(delta)/8.,
                             (jnp.abs(delta).sum(-1,keepdims=True)==1)],axis=1)
        moves = low.apply(w["controller"],x,method="_action_dist").mode()
        actions = jnp.where(goal==5,0,moves)
        return actions,(h,c,actions)

    if policy in ("grill","grillm","grillm_astar"):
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
    if policy not in ("grill","grillm","oracle","baseline","grillm_astar"):
        raise ValueError("Unknown comparison policy")
    rng,s = initial_board(N,nA,nF,nO,T,seed,agentCfg)
    tick = runner(N,nA,nF,T,policy)
    params = LBFEnvParams(max_steps_in_episode=steps,team_reward=True,move_penalty=0.,load_penalty=0.)
    memory = (jnp.zeros((nA,64)),jnp.zeros((nA,64)),jnp.zeros(nA,dtype=int))
    total = 0
    def snap():
        return dict(locs=s.agent_locs.tolist(),consumed=s.fruit_consumed.tolist(),ret=total)
    frames = [snap()]
    for _ in range(steps):
        draws = jnp.asarray([rng(2**32)/2**32 for _ in range(nA)])
        s,memory,actions,reward,done = tick(s,memory,draws,params)
        total += int(reward)
        frames.append(dict(snap(),action=int(actions[0]),mate_action=int(actions[1]),
                           actions=actions.tolist()))
        if bool(done):
            break
    return dict(meta=dict(grid_size=N,n_fruits=nF,fruit_names=["apple","orange","pear","mango","plum"][:T],
                          action_names=[a.name.capitalize() for a in Action]),
                episode=dict(seed=seed,steps=len(frames)-1,policy=policy,frames=frames,
                             max_reward=float(s.max_available_reward),
                             fruit_rewards=[FRUIT_REWARDS[t] for t in s.fruit_types.tolist()],
                             **{k:getattr(s,k).tolist() for k in
                                ("agent_levels","blocks","fruit_locs","fruit_levels","fruit_types")}))
