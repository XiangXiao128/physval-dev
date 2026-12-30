# SPDX-License-Identifier: Apache-2.0
"""Serve the fine-tuned StoreCups policy in the same OpenPI environment used for training."""

import argparse
from pathlib import Path


def inference_checkpoint(path: Path) -> Path:
    from scripts.g1_storecups.train import ASSET_ID

    checkpoint = path.expanduser().resolve()
    for required in (checkpoint / "params/_METADATA", checkpoint / "assets" / ASSET_ID / "norm_stats.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Incomplete StoreCups inference checkpoint: missing {required}")
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    from scripts.g1_storecups.train import make_config

    checkpoint = inference_checkpoint(args.checkpoint)
    policy = create_trained_policy(make_config(checkpoint), checkpoint)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
