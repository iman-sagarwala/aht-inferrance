"""Record LBF episodes for the static replay page (docs/index.html).

Run from the repo root:

    python scripts/export_lbf_episodes.py

Writes docs/episodes.js (window.LBF_DATA) and docs/icons/*.png.

Policies recorded, all on the repo's own LBFEnv in its evaluation setting
(no step or load penalties):

  random  uniform random actions
  oracle  env.oracle_policy, the repo's hand-written reference
  new_6   a NEW6 agent trained here from scratch. It needs no checkpoint: the
          low-level controller is env.load_or_move_towards (the alternative the
          repo already has commented out in NEW6.get_low_level_actions), so only
          the goal actor/critic and the LSTM encoder are learned.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import jax
import jax.numpy as jnp
import numpy as np

# Python >= 3.11 rejects jax arrays as dataclass defaults ("mutable default"),
# which the repo's env params use (e.g. LBFEnvParams.npc_type_dist). Turn such
# defaults into default_factory fields before the repo is imported.
import dataclasses

_get_field = dataclasses._get_field


def _get_field_allowing_jax_defaults(cls, a_name, a_type, *rest):
    default = cls.__dict__.get(a_name, dataclasses.MISSING)
    if isinstance(default, jax.Array):
        setattr(cls, a_name, dataclasses.field(default_factory=lambda d=default: d))
    return _get_field(cls, a_name, a_type, *rest)


dataclasses._get_field = _get_field_allowing_jax_defaults

from src.algos.new_6.new_6 import NEW6, N_GOALS
from src.environments import make
from src.environments.lbf.lbf import Action, LBFEnvParams

FRUIT_NAMES = ["apple", "orange", "pear", "mango", "plum"]  # same order as rendering.py
OVERLAPS = ["none", "partial", "full"]
POLICIES = {
    "new_6": "new_6 (trained here)",
    "oracle": "Oracle (repo reference)",
    "random": "Random",
}


class SelfContainedNEW6(NEW6):
    """NEW6 whose goal index picks a fruit and a scripted controller walks to it.

    Goals 0..n_fruits-1 are the fruits, the last goal is "do nothing". This is
    the variant left commented out in NEW6.get_low_level_actions; it removes the
    need for a pre-trained behaviour-cloning network.
    """

    def get_low_level_actions(self, key, params, obss, goal_idxs, states):
        def act(state, goal_idx):
            fruit = jnp.minimum(goal_idx, self.env.n_fruits - 1)
            return self.env.load_or_move_towards(
                key, state.agent_locs[0], state.fruit_locs[fruit], state
            )

        actions = jax.vmap(act)(states, goal_idxs)
        return jnp.where(goal_idxs >= N_GOALS - 1, Action.NONE.value, actions)


def train_new_6(env, env_params, seed, total_timesteps):
    algo = SelfContainedNEW6.create(
        env=env,
        env_params=env_params,
        total_timesteps=int(total_timesteps),
        eval_freq=max(int(total_timesteps) // 5, 16 * 1024),
        num_envs=16,
        num_steps=1024,
        num_epochs=2,
        num_minibatches=8,
        max_grad_norm=0.5,
        learning_rate=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_eps=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        normalize_observations=False,
        normalize_rewards=False,
        bc_net_params=None,  # unused by the scripted controller
        action_space_n=env.action_space(env_params).n,
        encoder_output_size=10,
    )
    t0 = time.time()
    ts, evaluation, _ = jax.block_until_ready(
        jax.jit(algo.train)(jax.random.PRNGKey(seed))
    )
    returns = np.asarray(evaluation[0]).mean(axis=1)
    print(f"trained new_6 in {time.time() - t0:.0f}s; eval returns: {np.round(returns, 2)}")
    policy, init_extra = algo.make_policy(ts)
    return jax.jit(policy), init_extra, [float(r) for r in returns]


def type_dist(env, learner_type, overlap):
    learner_prefs = env.prefs_support[learner_type]
    d = np.zeros(env.n_agent_types)
    for i in range(env.n_agent_types):
        shared = float((env.prefs_support[i] * learner_prefs).sum())
        if shared == 0:
            kind = "none"
        elif shared == float(learner_prefs.sum()):
            kind = "full"
        else:
            kind = "partial"
        d[i] = kind == overlap
    return jnp.asarray(d / d.sum())


def record(env, params, policy_name, policy, init_extra, seed):
    """Play one episode; returns the viewer's per-episode record."""
    rng = jax.random.PRNGKey(seed)
    rng_reset, rng = jax.random.split(rng)
    obs, state = env.reset(rng_reset, params)
    extra = init_extra

    def snap(s, ret, action, mate_action):
        return {
            "locs": np.asarray(s.agent_locs).tolist(),
            "consumed": [bool(c) for c in np.asarray(s.fruit_consumed)],
            "ret": round(float(ret), 4),
            "action": action,
            "mate_action": mate_action,
        }

    first = state
    frames = [snap(state, 0.0, None, None)]
    ret = 0.0
    for _ in range(params.max_steps_in_episode):
        rng, k_act, k_step = jax.random.split(rng, 3)
        if policy_name == "random":
            action = jax.random.randint(k_act, (), 0, env.num_actions)
        elif policy_name == "oracle":
            action = env.oracle_policy(k_act, state, 0)
        else:
            action, extra = policy(k_act, obs, state, extra)
        action = jnp.asarray(action, dtype=jnp.int32).reshape(())
        # step_env, not step: step() auto-resets and would lose the final frame
        obs, state, reward, done, info = env.step_env(k_step, state, action, params)
        ret += float(reward)
        frames.append(
            snap(state, ret, int(action), int(info["teammate_action"]))
        )
        if bool(done):
            break

    prefs = np.asarray(env.prefs_support)
    types = np.asarray(first.agent_types)
    return {
        "seed": seed,
        "steps": len(frames) - 1,
        "max_reward": round(float(first.max_available_reward), 4),
        "likes": [[int(v) for v in prefs[t]] for t in types[:2]],
        "agent_types": types.tolist(),
        "agent_levels": np.asarray(first.agent_levels).tolist(),
        "fruit_locs": np.asarray(first.fruit_locs).tolist(),
        "fruit_types": np.asarray(first.fruit_types).tolist(),
        "fruit_levels": np.asarray(first.fruit_levels).tolist(),
        "frames": frames,
    }


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs"))
    ap.add_argument("--boards", type=int, default=5, help="boards per policy and teammate type")
    ap.add_argument("--train-steps", type=float, default=2e6, help="env steps used to train new_6")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    env, default_params = make("lbf")
    # the page shows the evaluation setting
    eval_kwargs = dict(
        max_steps_in_episode=default_params.max_steps_in_episode,
        learner_agent_type=default_params.learner_agent_type,
        npc_policy_params=default_params.npc_policy_params,
        move_penalty=0.0,
        load_penalty=0.0,
    )

    print(f"training new_6 ({args.train_steps:.0e} steps)...")
    new6_policy, new6_extra, train_curve = train_new_6(
        env, default_params, args.seed, args.train_steps
    )
    policies = {"new_6": (new6_policy, new6_extra), "oracle": (None, {}), "random": (None, {})}

    episodes = []
    for overlap in OVERLAPS:
        params = LBFEnvParams(
            npc_type_dist=type_dist(env, default_params.learner_agent_type, overlap),
            **eval_kwargs,
        )
        for name, (policy, extra) in policies.items():
            for i in range(args.boards):
                # same index -> same seed -> same board under every policy
                ep = record(env, params, name, policy, extra, 1000 * (OVERLAPS.index(overlap) + 1) + i)
                ep.update(overlap=overlap, policy=name, index=i)
                episodes.append(ep)
            r = [e["frames"][-1]["ret"] for e in episodes if e["overlap"] == overlap and e["policy"] == name]
            print(f"{overlap:8s} {name:7s} mean return {np.mean(r):.2f}")

    data = {
        "meta": {
            "grid_size": env.grid_size,
            "n_fruits": env.n_fruits,
            "fruit_names": FRUIT_NAMES,
            "action_names": [a.name.capitalize() for a in Action],
            "overlaps": OVERLAPS,
            "policies": POLICIES,
            "episodes_per_cell": args.boards,
            "commit": git_commit(),
            "new_6_train_steps": int(args.train_steps),
            "new_6_train_returns": train_curve,
        },
        "episodes": episodes,
    }

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "episodes.js"), "w") as f:
        f.write("window.LBF_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")

    icons_src = os.path.join(ROOT, "src", "environments", "lbf", "icons")
    icons_dst = os.path.join(args.out, "icons")
    os.makedirs(icons_dst, exist_ok=True)
    for name in FRUIT_NAMES + ["agent"]:
        shutil.copy(os.path.join(icons_src, name + ".png"), icons_dst)

    print(f"wrote {args.out}/episodes.js ({len(episodes)} episodes) and icons/")


if __name__ == "__main__":
    main()
