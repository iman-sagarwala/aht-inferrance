"""Local LBF simulator window.

    python scripts/lbf_sim.py          # then open http://localhost:8765

The browser runs the shared Oracle simulator. /api/episode runs Python LBF.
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
import jax.numpy as jnp
from src.environments.lbf.lbf import LBFEnv, LBFEnvParams, NPCPolicyParams  # noqa: E402

ICONS = os.path.join(ex.ROOT, "src", "environments", "lbf", "icons")
FRUITS = ["apple", "orange", "pear", "mango", "plum"]
_envs = {}


DOCS = os.path.join(ex.ROOT, "docs")


class BaselineLBFEnv(LBFEnv):
    """Both the recorder and step_env dispatch through this method."""

    def oracle_policy(self, key, state, agent_idx):
        return self.original_oracle_policy(key, state, agent_idx)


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
    players = int(q.get("agents", ["2"])[0])
    if not 2 <= players <= 25 or fruits + players > grid * grid:
        raise ValueError("need 2–25 players and room for all fruits")
    policy = q.get("policy", ["oracle"])[0]
    if policy not in ("oracle", "baseline"):
        raise ValueError("policy must be oracle or baseline")
    env_class = BaselineLBFEnv if policy == "baseline" else LBFEnv
    key = (grid, fruits, types, players, policy)
    if key not in _envs:
        _envs[key] = env_class(
            grid_size=grid, n_players=players, n_fruits=fruits,
            n_fruit_types=types, max_player_level=4, include_agent_features=False,
        )
    env = _envs[key]
    # Neutral type IDs for the legacy observation schema. Oracle ignores them.
    params = dict(
        max_steps_in_episode=steps, learner_agent_type=0,
        npc_type_dist=jnp.zeros(env.n_agent_types).at[0].set(1.0),
        npc_policy_params=NPCPolicyParams(), move_penalty=0.0, load_penalty=0.0,
    )
    ep = ex.record(env, LBFEnvParams(**params), "oracle", None, {}, seed)
    ep.pop("likes", None)
    ep.update(policy=policy, index=0)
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
            if url.path in ("/", "/index.html", "/setup.html", "/oracle.js", "/runs.js"):
                name = url.path[1:] or "index.html"
                mime = "text/javascript" if name.endswith(".js") else "text/html"
                with open(os.path.join(DOCS, name), "rb") as f:
                    return self._send(200, f.read(), mime + "; charset=utf-8")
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
