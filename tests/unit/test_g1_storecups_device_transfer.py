# SPDX-License-Identifier: Apache-2.0
"""Exercise host-to-device placement on a JAX mesh."""

from pathlib import Path

import pytest


def test_batch_transfer_preserves_numpy_values(monkeypatch: pytest.MonkeyPatch) -> None:
    jax = pytest.importorskip("jax")
    np = pytest.importorskip("numpy")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts/g1_storecups"))
    from device_transfer import from_host

    cpu_devices = np.asarray(jax.devices("cpu"))
    mesh = jax.sharding.Mesh(cpu_devices, ("batch",))
    shard = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("batch"))
    x = np.arange(8 * len(cpu_devices), dtype=np.float32).reshape(-1, 4)
    result = from_host(x, shard, verify=True)
    np.testing.assert_array_equal(result, x)
    for part in result.addressable_shards:
        np.testing.assert_array_equal(part.data, x[part.index])
    normalized = x.astype(np.float64) / 7.0
    expected = normalized.astype(jax.dtypes.canonicalize_dtype(normalized.dtype))
    np.testing.assert_array_equal(np.asarray(from_host(normalized, shard, verify=True)), expected)
