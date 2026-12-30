# SPDX-License-Identifier: Apache-2.0
"""Evaluate non-overlapping action chunks over the entire StoreCups validation split."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

METRICS = ("flow_loss", "arm_mae_rad", "gripper_mae_units")


def windows(ends: list[int], horizon: int) -> Iterator[tuple[int, int, int]]:
    """Yield (episode position, split-global observation frame, valid target count)."""
    start = 0
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    for position, end in enumerate(ends):
        if end <= start:
            raise ValueError("episode ends must be strictly increasing")
        for frame in range(start, end, horizon):
            yield position, frame, min(horizon, end - frame)
        start = end


def save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def compare(before: dict, after: dict) -> dict:
    import numpy as np

    if before["protocol"] != after["protocol"]:
        raise ValueError("The paired evaluations must use identical protocols and prepared data")
    first, last = before["episodes"], after["episodes"]
    reference = [(row["episode_index"], row["frames"]) for row in first]
    if not first or reference != [(row["episode_index"], row["frames"]) for row in last]:
        raise ValueError("The paired evaluations must cover the same episodes and target frames")
    rng = np.random.default_rng(42)
    bootstrap = rng.integers(len(first), size=(10000, len(first)))
    differences = {}
    for metric in METRICS:
        diff = np.array([b[metric] - a[metric] for a, b in zip(first, last, strict=True)])
        differences[metric] = {
            "episode_macro_mean_delta": float(diff.mean()),
            "episode_bootstrap_95pct_ci": np.quantile(diff[bootstrap].mean(axis=1), [0.025, 0.975]).tolist(),
            "episodes_improved": int((diff < 0).sum()),
            "before_frame_weighted": before["frame_weighted"][metric],
            "after_frame_weighted": after["frame_weighted"][metric],
        }
    return {
        "before": before["checkpoint"],
        "after": after["checkpoint"],
        "protocol": before["protocol"],
        "difference_convention": "after minus before; lower is better",
        "episodes": len(reference),
        "frames": sum(n for _, n in reference),
        "metrics": differences,
    }


def evaluate(args: argparse.Namespace) -> dict:
    import jax
    import numpy as np
    from flax import nnx
    from openpi import transforms
    from openpi.models import model as model_lib
    from openpi.shared import normalize

    from prepare import StoreCupsDataset
    from train import ASSET_ID, make_config

    if args.batch_size <= 0:
        raise ValueError("batch_size must be positive")
    checkpoint = args.checkpoint.resolve()
    config = make_config(checkpoint)
    model = config.model.load(model_lib.restore_params(checkpoint / "params"))
    model.eval()
    graph, params = nnx.split(model)
    stats_path = checkpoint / "assets" / ASSET_ID
    stats = normalize.load(stats_path)
    dc = config.data.create(config.assets_dirs, config.model)
    adapt = transforms.compose(
        [*dc.data_transforms.inputs, transforms.Normalize(stats, use_quantiles=True), *dc.model_transforms.inputs]
    )
    unscale = transforms.Unnormalize({"actions": stats["actions"]}, use_quantiles=True)

    @jax.jit
    def predict(params: Any, batch: dict, key: Any) -> tuple[Any, Any]:
        policy = nnx.merge(graph, params)
        observation = model_lib.Observation.from_dict(batch)
        flow_key, action_key = jax.random.split(key)
        loss = policy.compute_loss(flow_key, observation, batch["actions"], train=False)
        actions = policy.sample_actions(action_key, observation, num_steps=10)
        return loss, actions

    horizon = config.model.action_horizon
    ds = StoreCupsDataset(args.data_dir, "val", horizon)
    starts = list(windows(ds.ends.tolist(), horizon))
    seed = jax.random.key(args.seed)
    totals = np.zeros((len(ds.episodes), len(METRICS)), dtype=np.float64)
    counts = np.zeros(len(ds.episodes), dtype=np.int64)
    for offset in range(0, len(starts), args.batch_size):
        batch_windows = starts[offset : offset + args.batch_size]
        raw = [ds[frame] for _, frame, _ in batch_windows]
        truth = np.stack([sample["actions"] for sample in raw])
        inputs = [adapt(sample) for sample in raw]
        # Keep final batch shape fixed; duplicated samples do not contribute to metrics.
        inputs.extend([inputs[-1]] * (args.batch_size - len(inputs)))
        batch = jax.tree.map(lambda *xs: np.stack(xs), *inputs)
        loss, actions = jax.device_get(predict(params, batch, jax.random.fold_in(seed, offset)))
        pred = unscale({"actions": actions[: len(raw), :, :16]})["actions"]
        err = np.abs(pred - truth)
        for n, (episode, _, valid) in enumerate(batch_windows):
            real = err[n, :valid]
            frame_arm = real[:, [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]].mean(axis=-1)
            frame_grip = real[:, [7, 15]].mean(axis=-1)
            values = np.column_stack([loss[n, :valid], frame_arm, frame_grip])
            if not np.isfinite(values).all():
                raise FloatingPointError(f"Nonfinite predictions in validation episode {episode}")
            totals[episode] += values.sum(axis=0, dtype=np.float64)
            counts[episode] += valid
        if offset % (20 * args.batch_size) == 0:
            print(f"Evaluated {offset + len(raw)}/{len(starts)} chunks", flush=True)
    if not np.array_equal(counts, np.diff(np.r_[0, ds.ends])):
        raise ValueError("Validation coverage differs from episode lengths")
    episodes = [
        {"episode_index": e["episode_index"], "frames": int(n), **dict(zip(METRICS, (total / n).tolist(), strict=True))}
        for e, n, total in zip(ds.episodes, counts, totals, strict=True)
    ]
    fingerprint = hashlib.sha256()
    for name in ("manifest.json", "prompt.txt", "val/episodes.json", "val/state.npy", "val/action.npy"):
        fingerprint.update((args.data_dir / name).read_bytes())
    return {
        "checkpoint": str(checkpoint),
        "frame_weighted": dict(zip(METRICS, (totals.sum(axis=0) / counts.sum()).tolist(), strict=True)),
        "protocol": {
            "prepared_split_sha256": fingerprint.hexdigest(),
            "norm_stats_sha256": hashlib.sha256((stats_path / "norm_stats.json").read_bytes()).hexdigest(),
            "horizon": horizon,
            "observation_stride": horizon,
            "sample_steps": 10,
            "seed": args.seed,
            "batch_size": args.batch_size,
            "anchors": len(starts),
            "target_frames": len(ds),
            "flow_loss_dimensions": config.model.action_dim,
            "physical_action_dimensions": 16,
        },
        "episodes": episodes,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest="mode", required=True)
    single = command.add_parser("evaluate")
    single.add_argument("--checkpoint", type=Path, required=True)
    single.add_argument("--data-dir", type=Path, required=True)
    single.add_argument("--batch-size", default=8, type=int)
    single.add_argument("--seed", default=723, type=int)
    paired = command.add_parser("compare")
    paired.add_argument("--before", type=Path, required=True)
    paired.add_argument("--after", type=Path, required=True)
    for sub in (single, paired):
        sub.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.mode == "evaluate":
        result = evaluate(args)
    else:
        result = compare(json.loads(args.before.read_text()), json.loads(args.after.read_text()))
    save_json(args.output, result)
    print(json.dumps(result.get("frame_weighted", result.get("metrics")), indent=2))


if __name__ == "__main__":
    main()
