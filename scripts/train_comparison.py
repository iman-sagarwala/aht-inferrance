"""Train small LBF comparison checkpoints. Run from the repo root with Python 3.11."""
import json
from pathlib import Path

import export_lbf_episodes as ex  # repository imports and dataclass shim
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from lbf_comparison import initial_board, MIN_EPISODE_STEPS
from lbf_policy import actor, encoder, controller, features, predict, scores, actions_for
from src.environments.lbf.lbf import LBFEnv, LBFEnvParams

BATCH, STEPS, ITERATIONS = 12, MIN_EPISODE_STEPS, 128
AGENTS, FRUITS = 4, 30


def imitate(key):
    # Goal-conditioned imitation on synthetic relative positions. No oracle reward input.
    params = controller.init(key, jnp.zeros((1, 5)), key)
    tx = optax.adam(0.004)
    def update(i, carry):
        weights, optimizer = carry
        d = jax.random.randint(jax.random.fold_in(key, i), (256, 2), -19, 20)
        y, x = d.T
        labels = jnp.where(abs(y) >= abs(x), jnp.where(y<0,1,2), jnp.where(x<0,3,4))
        labels = jnp.where(abs(y)+abs(x)==1, 5, labels)
        def loss(p):
            dist = controller.apply(p, features(d), method="_action_dist")
            return -dist.log_prob(labels).mean()
        updates, optimizer = tx.update(jax.grad(loss)(weights), optimizer)
        return optax.apply_updates(weights, updates), optimizer
    return jax.lax.fori_loop(0, 1500, update, (params, tx.init(params)))[0]


def train(policy, bc, boards, seed):
    """Independent PPO with shared parameters and simultaneous four-agent actions."""
    env = LBFEnv(20, AGENTS, FRUITS, 5, 4, include_agent_features=False)
    params = LBFEnvParams(max_steps_in_episode=STEPS, team_reward=True,
                          move_penalty=0., load_penalty=0.)
    recurrent = policy == "grillm"
    key, ka, kv, ke, kd = jax.random.split(jax.random.PRNGKey(seed), 5)
    critic = nn.Sequential([nn.Dense(32), nn.swish, nn.Dense(1)])
    decoder = nn.Dense(6)
    zeros = jnp.zeros((AGENTS,64))
    ctx_size = 23 + (10 if recurrent else 0)
    net = {policy: actor.init(ka, jnp.zeros((1,14+ctx_size))),
           "value": critic.init(kv, jnp.zeros((1,ctx_size)))}
    if recurrent:
        net["encoder"] = encoder.init(ke,(zeros,zeros),
                                      (jnp.zeros((AGENTS,1,29)),jnp.zeros((AGENTS,1),bool)))
        net["decoder"] = decoder.init(kd,jnp.zeros((1,10)))
    opt = optax.chain(optax.clip_by_global_norm(1.), optax.adam(0.003))
    optimizer = opt.init(net)

    def rollout(net, start, rng):
        def step(carry, k):
            s, mem = carry
            logits, (h,c), inputs = predict(net,policy,s,mem)
            fruit, ctx, mask, mate, x = inputs
            goals = jax.random.categorical(k, logits)
            logp = -optax.softmax_cross_entropy_with_integer_labels(logits, goals)
            moves = actions_for(bc,s,goals)
            _, s, reward, _, _ = env.step_env(k,s,moves,params)
            return (s,(h,c,moves)), (fruit,ctx,mask,x,moves[mate],goals,logp,reward)
        memory = (zeros,zeros,jnp.zeros(AGENTS,jnp.int32))
        return jax.lax.scan(step,(start,memory),jax.random.split(rng,STEPS))[1]

    @jax.jit
    def iteration(net, optimizer, batch, rng):
        fruit,ctx,mask,x,labels,goals,old,rewards = jax.vmap(
            rollout, in_axes=(None,0,0))(net,batch,jax.random.split(rng,BATCH))
        value = critic.apply(net["value"],ctx)[...,0]
        delta = rewards[...,None] + .99*jnp.pad(value[:,1:],((0,0),(0,1),(0,0))) - value
        def gae(carry, d):
            adv = d + .99*.95*carry
            return adv, adv
        adv = jax.lax.scan(gae, jnp.zeros_like(value[:,0]),delta.swapaxes(0,1),
                           reverse=True)[1].swapaxes(0,1)
        targets = value + adv
        adv = (adv-adv.mean())/(adv.std()+1e-6)

        def loss(p):
            logits = scores(p[policy],fruit,ctx,mask)
            logp = -optax.softmax_cross_entropy_with_integer_labels(logits,goals)
            ratio = jnp.exp(logp-old)
            surrogate = jnp.minimum(ratio*adv, jnp.clip(ratio,.8,1.2)*adv)
            entropy = -(jax.nn.softmax(logits)*jax.nn.log_softmax(logits)).sum(-1)
            err = critic.apply(p["value"],ctx)[...,0]-targets
            result = -surrogate.mean() + .25*jnp.mean(err**2) - .002*entropy.mean()
            if recurrent:
                # Train the recurrent embedding on each robot's nearest teammate action.
                seq = x.swapaxes(1,2).reshape((-1,STEPS,x.shape[-1]))
                init = jnp.zeros((len(seq),64))
                _,z = encoder.apply(p["encoder"],(init,init),
                                    (seq,jnp.zeros(seq.shape[:2],bool)))
                aux = decoder.apply(p["decoder"],z)
                y = labels.swapaxes(1,2).reshape((-1,STEPS))
                result += optax.softmax_cross_entropy_with_integer_labels(aux,y).mean()
            return result

        def epoch(_, carry):
            p, state = carry
            updates, state = opt.update(jax.grad(loss)(p),state,p)
            return optax.apply_updates(p,updates),state
        net, optimizer = jax.lax.fori_loop(0,4,epoch,(net,optimizer))
        return net, optimizer, rewards.sum(1).mean()

    returns = []
    for i in range(ITERATIONS):
        batch = jax.tree_util.tree_map(lambda a:a[i*BATCH:(i+1)*BATCH],boards)
        net,optimizer,ret = iteration(net,optimizer,batch,jax.random.fold_in(key,i))
        returns.append(float(ret))
        if i == 0 or (i+1)%8 == 0:
            print(policy,i+1,"mean team return",sum(returns[-8:])/len(returns[-8:]),flush=True)
    return {k:v for k,v in net.items() if k in (policy,"encoder")}


if __name__ == "__main__":
    print("Building matched simulator boards",flush=True)
    boards = [initial_board(20,AGENTS,FRUITS,0,5,100000+i)[1]
              for i in range(BATCH*ITERATIONS)]
    boards = jax.tree_util.tree_map(lambda *xs:jnp.stack(xs),*boards)
    bc = jax.jit(imitate)(jax.random.PRNGKey(12))
    weights = {"controller":bc}
    for policy,seed in [("grill",42),("grillm",43)]:
        print("Training",policy,flush=True)
        weights.update(train(policy,bc,boards,seed))
    data = {k:jax.tree_util.tree_map(lambda a:a.tolist(),v["params"])
            for k,v in weights.items()}
    Path("docs/weights.js").write_text("const LBFWeights = " + json.dumps(
        data, separators=(",",":"), allow_nan=False) + ";\n", newline="\n")
