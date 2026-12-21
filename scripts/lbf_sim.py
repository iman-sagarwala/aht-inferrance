"""Local LBF simulator window.

    python scripts/lbf_sim.py          # then open http://localhost:8765

Change grid size, number of fruits, fruit types, preferences, policy and seed in
the page; each "Run" simulates one episode on the repo's own LBFEnv and replays it.
Policies: random, oracle. (new_6 has to be retrained for every observation size,
so it is not offered here yet.)
"""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # reuse record() and the Python 3.11+ shim from the exporter

import export_lbf_episodes as ex  # noqa: E402  (must come first: installs the shim)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from src.environments.lbf.lbf import LBFEnv, LBFEnvParams, NPCPolicyParams  # noqa: E402

ICONS = os.path.join(ex.ROOT, "src", "environments", "lbf", "icons")
FRUITS = ["apple", "orange", "pear", "mango", "plum"]
_envs = {}


class RandomMateLBFEnv(LBFEnv):
    """LBFEnv whose teammate takes uniformly random actions instead of the heuristic."""

    def heuristic_policy(self, key, state, agent_idx, params):
        action = jax.random.randint(key, (), 0, self.num_actions)
        return action, jnp.int32(5)


def get_env(grid, fruits, types, mate="heuristic"):
    key = (grid, fruits, types, mate)
    if key not in _envs:
        cls = RandomMateLBFEnv if mate == "random" else LBFEnv
        _envs[key] = cls(
            grid_size=grid, n_players=2, n_fruits=fruits,
            n_fruit_types=types, max_player_level=2,
            # the agent-feature observation is only sized correctly for 3 fruit
            # types in lbf.py; oracle/random ignore observations anyway
            include_agent_features=False,
        )
    return _envs[key]


def simulate(q):
    def num(name, lo, hi):
        v = int(q[name][0])
        if not lo <= v <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
        return v

    grid = num("grid", 3, 15)
    fruits = num("fruits", 1, 12)
    types = num("types", 1, 5)
    steps = num("steps", 5, 100)
    seed = num("seed", 0, 10**9)
    likes = q["likes"][0]
    overlap = q["overlap"][0]
    policy = q["policy"][0]
    if len(likes) != types or set(likes) - {"0", "1"} or "1" not in likes:
        raise ValueError("the learner must like at least one fruit type")
    if fruits + 2 > grid * grid:
        raise ValueError("too many fruits for this grid")

    mate = q.get("mate", ["heuristic"])[0]
    env = get_env(grid, fruits, types, mate)
    learner_type = int(likes, 2)  # prefs_support is itertools.product([0,1]) order
    params = dict(
        max_steps_in_episode=steps,
        learner_agent_type=learner_type,
        npc_policy_params=NPCPolicyParams(),
        move_penalty=0.0,
        load_penalty=0.0,
    )
    if overlap != "any":
        dist = ex.type_dist(env, learner_type, overlap)
        if float(dist.sum()) == 0 or dist.sum() != dist.sum():
            raise ValueError(f"no teammate type gives '{overlap}' overlap with these preferences")
        params["npc_type_dist"] = dist
    ep = ex.record(env, LBFEnvParams(**params), policy, None, {}, seed)
    ep.update(overlap=overlap, policy=policy, index=0)
    return {
        "meta": {"grid_size": grid, "n_fruits": fruits, "fruit_names": FRUITS[:types],
                 "action_names": [a.name.capitalize() for a in ex.Action]},
        "episode": ep,
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        url = urlparse(self.path)
        try:
            if url.path == "/":
                with open(os.path.join(HERE, "lbf_sim.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if url.path.startswith("/icons/") and url.path.endswith(".png"):
                name = os.path.basename(url.path)
                with open(os.path.join(ICONS, name), "rb") as f:
                    return self._send(200, f.read(), "image/png")
            if url.path == "/api/episode":
                out = simulate(parse_qs(url.query))
                return self._send(200, json.dumps(out).encode(), "application/json")
            self._send(404, b"not found", "text/plain")
        except (ValueError, KeyError) as e:
            self._send(400, json.dumps({"error": str(e) or "bad request"}).encode(), "application/json")
        except FileNotFoundError:
            self._send(404, b"not found", "text/plain")

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    port = ap.parse_args().port
    print(f"LBF simulator on http://localhost:{port}  (Ctrl+C to stop)")
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()
