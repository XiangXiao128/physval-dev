# SPDX-License-Identifier: Apache-2.0
"""Contracts for the StoreCups training/timing adapter without accelerator dependencies."""

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts/g1_storecups/train.py"
_SPEC = importlib.util.spec_from_file_location("g1_storecups_train", _PATH)
train = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(train)


def test_projection_drops_compilation_and_measures_every_post_warmup_update() -> None:
    timing = train.time_estimate([100.0] + [1.25, 2.75] * 100, 1)
    assert timing["seconds_per_step_mean"] == 2
    assert timing["first_measured_step"] == 2
    assert timing["last_measured_step"] == 201
    assert timing["estimated_10000_training_hours"] == pytest.approx(20000 / 3600)
    assert timing["training_loop_seconds_including_compile"] == 500


def test_requires_held_camera_views() -> None:
    sample = {"image": dict.fromkeys(train.CAMERAS)}
    assert train.with_image_masks(sample)["image_mask"] == dict.fromkeys(train.CAMERAS, True)
    with pytest.raises(ValueError, match="three views"):
        train.with_image_masks({"image": {"stereo_right": None}})


def test_warmup_cannot_consume_all_observations() -> None:
    with pytest.raises(ValueError, match="one update"):
        train.time_estimate([3.0], 1)


@pytest.mark.parametrize(
    "request_value,mask,expected",
    [
        (1, None, "0"),
        ("2", None, "0,1"),
        (1, "GPU-A,GPU-B", "GPU-A"),
        (2, "2,0,3", "2,0"),
        ("all", "3,1", "3,1"),
        ("all", None, None),
    ],
)
def test_gpu_selection_preserves_existing_device_order(
    request_value: int | str, mask: str | None, expected: str | None
) -> None:
    env = {} if mask is None else {"CUDA_VISIBLE_DEVICES": mask}
    assert train.select_gpu_visibility(request_value, env).get("CUDA_VISIBLE_DEVICES") == expected
    assert env.get("CUDA_VISIBLE_DEVICES") == mask


@pytest.mark.parametrize(
    "request_value,mask",
    [(0, None), ("0", None), (False, None), (3, "1,0"), (1, ""), (1, "-1"), (2, "2,-1,3"), (2, "2,,3")],
)
def test_invalid_gpu_selection_raises_before_starting_jax(request_value: int | str, mask: str | None) -> None:
    env = {} if mask is None else {"CUDA_VISIBLE_DEVICES": mask}
    with pytest.raises(ValueError):
        train.select_gpu_visibility(request_value, env)


def test_training_batches_span_epochs_and_split_on_available_devices(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    jax = pytest.importorskip("jax")
    np = pytest.importorskip("numpy")
    pytest.importorskip("openpi.models.model")
    monkeypatch.syspath_prepend(str(_PATH.parent))
    devices = jax.devices("cpu")
    shape = (2 * len(devices), 1)
    mesh = jax.sharding.Mesh(np.asarray(devices), ("batch",))
    layout = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
    batches = []
    for offset in (0, 100):
        values = np.arange(shape[0], dtype=np.float32).reshape(shape) + offset
        batches.append({"image": {}, "image_mask": {}, "state": values, "actions": values[:, None, :]})
    stream = train.device_batches(SimpleNamespace(torch_loader=batches), layout)
    for expected in (batches[0], batches[1], batches[0]):
        obs, actions = next(stream)
        np.testing.assert_array_equal(obs.state, expected["state"])
        assert len(actions.addressable_shards) == len(devices)
        for shard in actions.addressable_shards:
            np.testing.assert_array_equal(shard.data, expected["actions"][shard.index])
