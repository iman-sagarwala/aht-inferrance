"""Train small LBF comparison checkpoints. Run from the repo root with Python 3.11."""
import json
from pathlib import Path

import export_lbf_episodes as ex  # repository imports and dataclass shim
import jax
import jax.numpy as jnp
import optax
from flax import linen as nn
from rejax.networks import DiscretePolicy
from src.algos.new_5.new_5 import NEW5
from src.algos.new_6.new_6 import NEW6
from src.environments.lbf.lbf import LBFEnv, LBFEnvParams

controller = DiscretePolicy(6, (32, 32), nn.swish)
iterations = 64


def features(d):
    return jnp.concatenate([jnp.sign(d), jnp.abs(d) / 8.,
                            (jnp.abs(d).sum(-1, keepdims=True) == 1).astype(float)], -1)


def imitate(key):
    # Goal-conditioned imitation on synthetic relative positions. No oracle reward input.
    params = controller.init(key, jnp.zeros((1, 5)), key)
    tx = optax.adam(0.004)
    def update(i, carry):
        weights, optimizer = carry
        d = jax.random.randint(jax.random.fold_in(key, i), (256, 2), -7, 8)
        y, x = d.T
        labels = jnp.where(abs(y) >= abs(x), jnp.where(y<0,1,2), jnp.where(x<0,3,4))
        labels = jnp.where(abs(y)+abs(x)==1, 5, labels)
        def loss(p):
            dist = controller.apply(p, features(d), method="_action_dist")
            return -dist.log_prob(labels).mean()
        updates, optimizer = tx.update(jax.grad(loss)(weights), optimizer)
        return optax.apply_updates(weights, updates), optimizer
    return jax.lax.fori_loop(0, 500, update, (params, tx.init(params)))[0]


def move(weights, starts, targets):
    dist = controller.apply(weights, features(targets-starts), method="_action_dist")
    return dist.mode()


class TrialEnv(LBFEnv):
    def oracle_policy(self, key, state, agent_idx):
        # Training partner follows the nearest remaining fruit.
        pos = state.agent_locs[agent_idx]
        distances = jnp.abs(state.fruit_locs-pos).sum(-1)
        goal = jnp.argmin(jnp.where(state.fruit_consumed, 999, distances))
        return move(bc, pos[None], state.fruit_locs[goal][None])[0]


class TrialController:
    def get_low_level_actions(self, key, params, obss, goal_idxs, states):
        fruit = states.fruit_locs[jnp.arange(goal_idxs.shape[0]), jnp.minimum(goal_idxs, 4)]
        action = move(bc, states.agent_locs[:, 0], fruit)
        return jnp.where(goal_idxs == 5, 0, action)


class Grill(TrialController, NEW5):
    pass


class GrillM(TrialController, NEW6):
    pass


def export(params):
    return jax.tree_util.tree_map(lambda v: v.tolist(), params["params"])


if __name__ == "__main__":
    bc = jax.jit(imitate)(jax.random.PRNGKey(12))
    weights = {"controller": export(bc)}
    for name, cls in [("grill", Grill), ("grillm", GrillM)]:
        print("Training", name, flush=True)
        env = TrialEnv(8, 2, 5, 5, 4, include_agent_features=False)
        kwargs = dict(action_space_n=6, encoder_output_size=10) if cls == GrillM else {}
        algo = cls.create(env=env, env_params=LBFEnvParams(move_penalty=0., load_penalty=0., team_reward=True),
                          num_envs=16, num_steps=64, num_epochs=3, num_minibatches=4,
                          total_timesteps=iterations*1024, eval_freq=iterations*1024,
                          max_grad_norm=0.5, learning_rate=0.001, gamma=0.99,
                          normalize_observations=False, normalize_rewards=False,
                          bc_net_params=None, **kwargs)
        ts = algo.init_state(jax.random.PRNGKey(42))
        train = jax.jit(lambda ts: algo.train_iteration(ts)[0])
        for i in range(iterations):
            ts = train(ts)
            if i % 16 == 0:
                print(i, int(ts.global_step))
        weights[name] = export(ts.goal_actor_ts.params)
        if cls == GrillM:
            weights["encoder"] = export(ts.encoder_ts.params)
        print(jax.tree_util.tree_map(lambda v: v.shape, ts.goal_actor_ts.params))
    Path("docs/weights.js").write_text("const LBFWeights = " + json.dumps(
        weights, separators=(",",":"), allow_nan=False) + ";\n", newline="\n")
