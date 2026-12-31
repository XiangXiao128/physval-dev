# SPDX-License-Identifier: Apache-2.0
"""Train pi05_base on prepared StoreCups upper-body demonstrations with the official JAX trainer."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import dataclasses
import functools
import importlib.util
import json
import logging
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any, Iterator

REPO = Path(__file__).resolve().parents[2]
ASSET_ID = "g1_dex1_storecups"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ACTION_WIDTH = 16


def with_image_masks(sample: dict) -> dict:
    if set(sample["image"]) != set(CAMERAS):
        raise ValueError(f"StoreCups expects the three views {CAMERAS}")
    return {**sample, "image_mask": dict.fromkeys(CAMERAS, True)}


def robot_actions(output: dict) -> dict:
    return {**output, "actions": output["actions"][..., :ACTION_WIDTH]}


def storecups_transforms(_model: Any) -> Any:
    from openpi import transforms

    return transforms.Group(inputs=[with_image_masks], outputs=[robot_actions])


def input_transforms(data_config: Any, norms: dict) -> list[Any]:
    """Apply the same robot mapping, quantile normalization and model transforms to both splits."""
    from openpi import transforms

    return [
        *data_config.data_transforms.inputs,
        transforms.Normalize(norms, use_quantiles=True),
        *data_config.model_transforms.inputs,
    ]


def make_config(base_checkpoint: Path, batch_size: int = 8, steps: int = 300, seed: int = 42) -> Any:
    """The same config can be passed to openpi.policies.policy_config.create_trained_policy."""
    from flax import nnx
    from openpi.models.pi0_config import Pi0Config
    from openpi.shared.nnx_utils import PathRegex
    from openpi.training import config, optimizer, weight_loaders

    model = Pi0Config(pi05=True, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")
    return config.TrainConfig(
        name="pi05_g1_storecups_lora",
        exp_name="storecups",
        model=model,
        data=config.SimpleDataConfig(
            repo_id="unitreerobotics/G1_Dex1_StoreCups",
            assets=config.AssetsConfig(asset_id=ASSET_ID),
            data_transforms=storecups_transforms,
        ),
        # Freeze the vision tower and projections as well as the non-LoRA language weights.
        freeze_filter=nnx.Not(PathRegex(".*lora.*")),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(base_checkpoint.resolve() / "params")),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=100, peak_lr=5e-5, decay_steps=10_000, decay_lr=5e-6),
        ema_decay=None,
        seed=seed,
        batch_size=batch_size,
        num_train_steps=steps,
        wandb_enabled=False,
    )


def training_stats(data_dir: Path) -> dict:
    import numpy as np
    from openpi.shared.normalize import NormStats

    stats = {}
    for key, filename in (("state", "state.npy"), ("actions", "action.npy")):
        values = np.load(data_dir / "train" / filename, mmap_mode="r")
        if values.ndim != 2 or values.shape[1] != ACTION_WIDTH or not np.isfinite(values).all():
            raise ValueError(f"Invalid finite [N,{ACTION_WIDTH}] data in train/{filename}")
        q01, q99 = np.quantile(values, [0.01, 0.99], axis=0).astype(np.float32)
        stats[key] = NormStats(
            mean=values.mean(axis=0, dtype=np.float64).astype(np.float32),
            std=values.std(axis=0, dtype=np.float64).astype(np.float32),
            q01=q01,
            q99=q99,
        )
    return stats


def time_estimate(durations: list[float], warmup: int) -> dict:
    measured = durations[warmup:]
    if not measured:
        raise ValueError("At least one update after warm-up is required")
    mean = statistics.mean(measured)
    return {
        "first_measured_step": warmup + 1,
        "last_measured_step": len(durations),
        "seconds_per_step_mean": mean,
        "seconds_per_step_median": statistics.median(measured),
        "estimated_10000_training_hours": 10_000 * mean / 3600,
        "training_loop_seconds_including_compile": sum(durations),
    }


def load_trainer(openpi_src: Path) -> Any:
    path = openpi_src / "scripts/train.py"
    spec = importlib.util.spec_from_file_location("upstream_openpi_train", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load the OpenPI trainer from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_gpu_visibility(gpus: str | int, env: dict[str, str]) -> dict[str, str]:
    """Select from the existing CUDA visibility mask before any accelerator backend starts."""
    selected = env.copy()
    if gpus == "all":
        return selected
    if not (type(gpus) is int or (isinstance(gpus, str) and gpus.isdecimal())) or int(gpus) < 1:
        raise ValueError("gpus must be 'all' or a positive device count")
    count = int(gpus)
    mask = selected.get("CUDA_VISIBLE_DEVICES")
    if mask is None:
        visible = [str(index) for index in range(count)]
    else:
        visible = []
        for token in mask.split(","):
            device = token.strip()
            if device in ("", "-1"):
                break
            visible.append(device)
        if len(visible) < count:
            raise ValueError(f"Requested {count} GPUs but CUDA_VISIBLE_DEVICES={mask!r}")
    selected["CUDA_VISIBLE_DEVICES"] = ",".join(visible[:count])
    return selected


def device_batches(torch_loader: Any, layout: Any) -> Iterator[Any]:
    """Yield host-collated global batches in shuffle order, repeating at epoch boundaries."""
    import jax
    from openpi.models.model import Observation

    if __package__:
        from .device_transfer import from_host
    else:
        from device_transfer import from_host

    first = True
    while True:
        for raw in torch_loader.torch_loader:
            inputs = Observation.from_dict(raw), raw["actions"]
            yield jax.tree.map(lambda value: from_host(value, layout, verify=first), inputs)
            first = False


def run(args: argparse.Namespace) -> None:
    os.environ.setdefault("OPENPI_DATA_HOME", str(REPO / "artifacts/openpi-cache"))
    selection = select_gpu_visibility(args.gpus, dict(os.environ))
    if "CUDA_VISIBLE_DEVICES" in selection:
        os.environ["CUDA_VISIBLE_DEVICES"] = selection["CUDA_VISIBLE_DEVICES"]
    if args.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

    import jax
    import numpy as np
    from flax import nnx
    from openpi.shared import normalize
    from openpi.training import checkpoints, data_loader, sharding

    if __package__:
        from .device_transfer import from_host
        from .prepare import StoreCupsDataset
    else:
        from device_transfer import from_host
        from prepare import StoreCupsDataset

    devices = jax.local_devices()
    if not devices or any(device.platform != "gpu" for device in devices) or jax.process_count() != 1:
        raise RuntimeError(f"Single-host GPU training requires local CUDA devices; found {devices}")
    if args.gpus != "all" and len(devices) != int(args.gpus):
        raise ValueError(f"Requested {args.gpus} GPUs but only {len(devices)} are visible")
    if args.batch_size % len(devices):
        raise ValueError(f"Global batch size {args.batch_size} must be divisible by {len(devices)} GPUs")
    if args.save_every is not None and args.save_every < 1:
        raise ValueError("save_every must be positive")
    if not 0 <= args.warmup < args.steps or args.batch_size < 1 or args.workers < 0:
        raise ValueError("Require 0 <= warmup < steps, positive batch size and nonnegative workers")
    if not (args.base_checkpoint / "params").is_dir():
        raise FileNotFoundError(f"Missing pi05_base params under {args.base_checkpoint}")
    trainer = load_trainer(args.openpi_src)
    config = make_config(args.base_checkpoint, args.batch_size, args.steps, args.seed)
    raw = StoreCupsDataset(args.data_dir, "train", config.model.action_horizon)
    norms = training_stats(args.data_dir)
    data_config = dataclasses.replace(config.data.create(config.assets_dirs, config.model), norm_stats=norms)
    dataset = data_loader.TransformedDataset(raw, input_transforms(data_config, norms))
    args.output_dir.mkdir(exist_ok=False, parents=True)
    normalize.save(args.output_dir / "assets" / ASSET_ID, norms)
    mesh = sharding.make_mesh(1)
    data_sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    replicated = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    torch_loader = data_loader.TorchDataLoader(
        dataset, args.batch_size, sharding=data_sharding, shuffle=True, num_workers=args.workers, seed=args.seed
    )
    loader = data_loader.DataLoaderImpl(data_config, torch_loader)
    train_rng, init_rng = jax.random.split(jax.random.key(args.seed))
    # Initialize the base weights and fresh optimizer once. On hosts without reliable GPU peer copies,
    # explicitly replicate the initialized state from host memory before the very first training update.
    init_mesh = jax.sharding.Mesh(np.asarray(devices[:1]).reshape(1, 1), mesh.axis_names)
    state, state_sharding = trainer.init_train_state(config, init_rng, init_mesh, resume=False)
    if len(devices) > 1:
        state_sharding = sharding.fsdp_sharding(state, mesh)
        state = jax.tree.map(functools.partial(from_host, verify=True), state, state_sharding)
        train_rng = jax.random.wrap_key_data(from_host(jax.random.key_data(train_rng), replicated, verify=True))
    print(f"Training from base weights, step 0, devices {devices}, global batch {args.batch_size}", flush=True)
    jax.block_until_ready(state)
    trainable = state.params.filter(config.trainable_filter).flat_state()
    if not trainable or any("lora" not in "/".join(map(str, path)) for path in trainable):
        raise RuntimeError("Expected exclusively LoRA adapter parameters")
    manifest = {
        "base_checkpoint": str(args.base_checkpoint.resolve()),
        "prepared_dataset": str(args.data_dir.resolve()),
        "train_samples": len(dataset),
        "total_parameters": sum(
            variable.value.size for variable in state.params.filter(nnx.Param).flat_state().values()
        ),
        "trainable_parameters": sum(variable.value.size for variable in trainable.values()),
        "trainable_tensors": len(trainable),
        "gpu": devices[0].device_kind,
        "gpu_count": len(devices),
        "devices": [{"id": device.id, "kind": device.device_kind} for device in devices],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "initial_step": int(state.step),
        "batch_size": args.batch_size,
        "seed": args.seed,
        "workers": args.workers,
        "prediction_horizon": config.model.action_horizon,
        "physical_action_dim": ACTION_WIDTH,
        "model_action_dim": config.model.action_dim,
        "action_convention": "absolute left_arm[7], left_gripper[1], right_arm[7], right_gripper[1]",
    }
    probe_path = next(iter(trainable))
    initial_probe = np.array(trainable[probe_path].value)
    del trainable
    (args.output_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    update = jax.jit(
        functools.partial(trainer.train_step, config),
        in_shardings=(replicated, state_sharding, data_sharding),
        out_shardings=(state_sharding, replicated),
        donate_argnums=(1,),
    )
    if args.save_step_zero:
        import orbax.checkpoint as ocp

        if int(state.step) != 0 or state.ema_params is not None:
            raise ValueError("Expected a freshly initialized LoRA state before the first update")
        snapshot = args.output_dir.resolve() / "snapshots/0"
        snapshot.mkdir(parents=True)
        normalize.save(snapshot / "assets" / ASSET_ID, norms)
        with ocp.PyTreeCheckpointer() as checkpointer:
            checkpointer.save(snapshot / "params", ocp.args.PyTreeSave({"params": state.params}))

    iterator = device_batches(torch_loader, data_sharding)
    durations = []
    manager, _ = checkpoints.initialize_checkpoint_dir(
        args.output_dir / "checkpoints", keep_period=None, overwrite=False, resume=False
    )
    with (
        manager,
        (args.output_dir / "steps.jsonl").open("x", buffering=1) as log,
        (
            SummaryWriter(log_dir=str(args.output_dir / "tensorboard"), flush_secs=5)
            if args.tensorboard
            else nullcontext()
        ) as writer,
    ):
        for step in range(1, args.steps + 1):
            started = time.monotonic()
            batch = next(iterator)
            with sharding.set_mesh(mesh):
                state, info = update(train_rng, state, batch)
            jax.block_until_ready((state, info))
            metrics = {key: float(value) for key, value in info.items()}
            if not all(math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError(f"Nonfinite training metrics at step {step}: {metrics}")
            durations.append(time.monotonic() - started)
            record = {"step": step, "seconds": durations[-1], **metrics}
            print(json.dumps(record), file=log)
            if writer is not None:
                for key, value in record.items():
                    if key != "step":
                        writer.add_scalar(f"train/{key}", value, global_step=step)
            if step == 1 or step % 10 == 0:
                print(json.dumps(record), flush=True)
            if step == args.steps or (args.save_every and step % args.save_every == 0):
                if int(state.step) != step:
                    raise RuntimeError(f"Expected {step} updates, observed {int(state.step)}")
                started = time.monotonic()
                checkpoints.save_state(manager, state, loader, step)
                manager.wait_until_finished()
                if manager.latest_step() != step:
                    raise RuntimeError(f"Checkpoint manager did not commit update {step}")
                checkpoint_seconds = time.monotonic() - started
        del iterator, batch
        summary = time_estimate(durations, args.warmup)
        summary["final_checkpoint_seconds"] = checkpoint_seconds
        # Restore using the saved step and sharding/dtype templates without keeping two copies of the model.
        trained_probe = np.array(state.params.flat_state()[probe_path].value)
        changed = bool(np.any(initial_probe != trained_probe))
        if not changed:
            raise RuntimeError("The monitored LoRA tensor did not change during training")
        # Request a single-device template for the final integrity check.
        single_layout = jax.sharding.NamedSharding(init_mesh, jax.sharding.PartitionSpec())
        template = jax.tree.map(lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=single_layout), state)
        del state
        restored = checkpoints.restore_state(manager, template, loader, args.steps)
        if int(restored.step) != args.steps or not np.array_equal(
            restored.params.flat_state()[probe_path].value, trained_probe
        ):
            raise RuntimeError("Restored step or trained adapter weights differ from the saved run")
    # A held-out batch uses the restored parameters and training-only normalization.
    val = StoreCupsDataset(args.data_dir, "val", config.model.action_horizon)
    val_dataset = data_loader.TransformedDataset(val, input_transforms(data_config, norms))
    val_sharding = jax.sharding.NamedSharding(init_mesh, jax.sharding.PartitionSpec(sharding.DATA_AXIS))
    val_loader = data_loader.TorchDataLoader(
        val_dataset, args.batch_size, sharding=val_sharding, shuffle=True, seed=args.seed, num_workers=0
    )

    @jax.jit
    def validation_loss(params: Any, obs: Any, actions: Any) -> Any:
        model = nnx.merge(restored.model_def, params)
        model.eval()
        return model.compute_loss(jax.random.key(args.seed), obs, actions, train=False).mean()

    # Orbax can retain the saved mesh even when given a single-device template.
    # Place the restored parameters and validation observations on the same GPU.
    validation_params = restored.params
    if len(devices) > 1:
        validation_params = jax.tree.map(lambda value: from_host(value, single_layout), validation_params)
    with sharding.set_mesh(init_mesh):
        heldout = float(validation_loss(validation_params, *next(device_batches(val_loader, val_sharding))))
    if not math.isfinite(heldout):
        raise FloatingPointError(f"Nonfinite held-out flow loss: {heldout}")
    summary.update(
        checkpoint_restored_step=int(restored.step),
        completed_at_ns=time.time_ns(),
        changed_adapter_tensor="/".join(map(str, probe_path)),
        validation_examples=args.batch_size,
        validation_flow_loss=heldout,
    )
    (args.output_dir / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--base-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path, help="New run directory")
    parser.add_argument("--openpi-src", type=Path, default=REPO / "artifacts/openpi-src")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--gpus", default="1", help="Number of visible GPUs to use, or all (default: 1)")
    parser.add_argument("--save-every", type=int, help="Periodically replace the latest checkpoint during this run")
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--save-step-zero", action="store_true", help="Keep the initialized inference weights")
    parser.add_argument("--tensorboard", action="store_true", help="Write per-step TensorBoard scalars")
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    logging.basicConfig(level=logging.INFO)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
