"""Shared, variable-size goal policy for the comparison trainer and Python simulator."""
import jax
import jax.numpy as jnp
from flax import linen as nn
from rejax.networks import DiscretePolicy
from src.algos.models import LSTMEncoder

controller = DiscretePolicy(6, (32, 32), nn.swish)
encoder = LSTMEncoder(output_size=10)


class GoalScore(nn.Module):
    """One shared logit per fruit, plus a separate idle candidate."""
    @nn.compact
    def __call__(self, x):
        for width in (16, 16):
            x = nn.swish(nn.Dense(width)(x))
        return nn.Dense(1)(x)[..., 0]


actor = GoalScore()


def features(delta):
    return jnp.concatenate([jnp.sign(delta), jnp.abs(delta) / 20.,
                            jnp.abs(delta).sum(-1, keepdims=True) == 1], -1)


def observe(s):
    pos, levels = s.agent_locs, s.agent_levels
    n = len(pos)
    mate = jnp.argmin(jnp.abs(pos[:, None]-pos).sum(-1)+1000*jnp.eye(n), axis=1)
    own = jnp.column_stack((pos/20., levels/4.))
    team = (own.sum(0)-own)/(n-1)
    delta = s.fruit_locs-pos[:, None]
    d = jnp.abs(delta).sum(-1)
    gap = s.fruit_levels-levels[:, None]
    types = jax.nn.one_hot(s.fruit_types, 5)
    fruit = jnp.concatenate([delta/20., jnp.stack([
        d/20., 1/jnp.maximum(d, 1), d == 1, gap/7., gap <= 0,
        d[mate]/20., gap <= levels[mate, None]], -1),
        jnp.broadcast_to(types, (*d.shape, 5))], -1)
    valid = ~s.fruit_consumed
    avg = (fruit * valid[None, :, None]).sum(1)/jnp.maximum(valid.sum(), 1)
    context = jnp.concatenate([own, own[mate], team, avg], -1)
    candidates = jnp.pad(fruit, ((0,0),(0,1),(0,0)))
    return candidates, context, jnp.append(valid, True), mate


def scores(params, candidates, context, mask):
    ctx = jnp.broadcast_to(context[..., None, :], (*candidates.shape[:-1], context.shape[-1]))
    logits = actor.apply(params, jnp.concatenate([candidates, ctx], -1))
    return jnp.where(mask[..., None, :], logits, -1e9)


def predict(weights, policy, state, memory):
    h, c, prev = memory
    candidates, ctx, mask, mate = observe(state)
    x = jnp.concatenate([ctx, jax.nn.one_hot(prev, 6)], -1)
    if policy == "grillm":
        (c,h),z = encoder.apply(weights["encoder"], (c,h),
                                (x[:,None], jnp.zeros((len(prev),1),bool)))
        ctx = jnp.concatenate([ctx, z[:,0]], -1)
    logits = scores(weights[policy], candidates, ctx, mask)
    return logits, (h,c), (candidates, ctx, mask, mate, x)


def actions_for(bc, s, goals):
    count = len(s.fruit_locs)
    delta = s.fruit_locs[jnp.minimum(goals, count-1)]-s.agent_locs
    moves = controller.apply(bc, features(delta), method="_action_dist").mode()
    return jnp.where(goals == count, 0, moves)
