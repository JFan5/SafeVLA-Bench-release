"""Generic policy server: run inside a model's venv, load the adapter's Server, serve websocket.

    python -m safevla.evalkit.serve --adapter fake --benchmark libero-spatial --port 8000 --config '{...}'
"""
from __future__ import annotations

import argparse
import json
import logging

from safevla.evalkit import tap
from safevla.evalkit.policy import load_adapter
from safevla.evalkit.transports import serve_websocket


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", default="{}", help="the model config's section for this benchmark, as JSON")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s pid=%(process)d %(levelname)s %(message)s")
    cfg = json.loads(args.config)
    tap.install(args.adapter, seed=args.seed)  # no-op unless SAFEVLA_TAP is set (P3 equivalence check)
    server = load_adapter(args.adapter).Server(cfg, args.benchmark, args.seed)
    logging.info("serving adapter=%s benchmark=%s seed=%d port=%d", args.adapter, args.benchmark, args.seed, args.port)
    serve_websocket(server.infer, args.port, {"adapter": args.adapter, "seed": args.seed})


if __name__ == "__main__":
    main()
