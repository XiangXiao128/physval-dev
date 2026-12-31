# SPDX-License-Identifier: Apache-2.0
"""Serve the fine-tuned StoreCups policy in the same OpenPI environment used for training."""

import argparse
from pathlib import Path


def inference_checkpoint(path: Path, base_norm_stats: Path | None = None) -> Path:
    from scripts.g1_storecups.train import ASSET_ID

    checkpoint = path.expanduser().resolve()
    stats = base_norm_stats or checkpoint / "assets" / ASSET_ID
    for required in (checkpoint / "params/_METADATA", stats / "norm_stats.json"):
        if not required.is_file():
            raise FileNotFoundError(f"Incomplete StoreCups inference checkpoint: missing {required}")
    return checkpoint


def resolve_policy(entry: dict) -> tuple[Path, Path | None]:
    stats = Path(entry["base_norm_stats"]).expanduser().resolve() if "base_norm_stats" in entry else None
    return inference_checkpoint(Path(entry["path"]), stats), stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--base-norm-stats", type=Path, help="Serve the original pi05_base with these G1 statistics")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    import dataclasses
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared import normalize
    from openpi.policies.policy_config import create_trained_policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    from scripts.g1_storecups.train import make_config

    checkpoint = inference_checkpoint(args.checkpoint, args.base_norm_stats)
    config = make_config(checkpoint)
    stats = None
    if args.base_norm_stats:
        config = dataclasses.replace(config, model=Pi0Config(pi05=True))
        stats = normalize.load(args.base_norm_stats)
    policy = create_trained_policy(config, checkpoint, norm_stats=stats)
    WebsocketPolicyServer(policy, host="127.0.0.1", port=args.port).serve_forever()


if __name__ == "__main__":
    main()
