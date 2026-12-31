"""Local LBF simulator window.

    python scripts/lbf_sim.py          # then open http://localhost:8765

The browser runs the four-board comparison. /api/episode runs Python LBF.
"""

import argparse
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # reuse the Python 3.11+ shim from the exporter

import export_lbf_episodes as ex  # noqa: E402  (must come first: installs the shim)
from lbf_comparison import episode, MIN_EPISODE_STEPS

DOCS = os.path.join(ex.ROOT, "docs")
ICONS = os.path.join(DOCS, "icons")


def simulate(q, compare=False):
    def num(name, lo, hi, default):
        v = int(q.get(name, [default])[0])
        if not lo <= v <= hi:
            raise ValueError(f"{name} must be between {lo} and {hi}")
        return v

    cfg = dict(N=num("grid",3,50,20), nA=num("agents",2,25,4),
               nF=num("fruits",1,100,30), nO=num("obst",0,300,0),
               T=num("types",1,5,5), steps=MIN_EPISODE_STEPS,
               seed=num("seed",0,10**9,0))
    if cfg["nA"] + cfg["nF"] + cfg["nO"] > cfg["N"]**2:
        raise ValueError("Too many agents, blocks and fruits")
    if "levels" in q:
        levels = [int(x) for x in q["levels"][0].split(",")]
        if len(levels)!=cfg["nA"] or any(x<1 or x>9 for x in levels):
            raise ValueError("Supply one level (1–9) per agent")
        cfg["agentCfg"] = [dict(level=x) for x in levels]
    policy = q.get("policy", ["grill"])[0]
    result = episode(**cfg, policy=policy)
    if compare:
        order = ("grillm", "baseline", "grill", "forager", "dispatch")
        if policy not in order:
            raise ValueError("Select a comparison policy or use /api/episode for standalone runs")
        result["comparisons"] = [episode(**cfg, policy=p)["episode"] for p in order if p != policy]
    return result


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
            if url.path in ("/", "/index.html", "/setup.html", "/oracle.js", "/runs.js",
                            "/weights.js", "/trial.js", "/comparison.js", "/comparison.css"):
                name = url.path[1:] or "index.html"
                mime = {".js":"text/javascript", ".css":"text/css"}.get(os.path.splitext(name)[1], "text/html")
                with open(os.path.join(DOCS, name), "rb") as f:
                    return self._send(200, f.read(), mime + "; charset=utf-8")
            if url.path.startswith("/icons/") and url.path.endswith(".png"):
                name = os.path.basename(url.path)
                with open(os.path.join(ICONS, name), "rb") as f:
                    return self._send(200, f.read(), "image/png")
            if url.path in ("/api/episode", "/api/compare"):
                out = simulate(parse_qs(url.query), url.path == "/api/compare")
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
