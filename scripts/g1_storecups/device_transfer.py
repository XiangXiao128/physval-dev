# SPDX-License-Identifier: Apache-2.0
"""Place NumPy-compatible tensors on a single-host JAX mesh."""


def from_host(value: object, sharding: object, *, verify: bool = False) -> object:
    """Place each local shard from host RAM; never stage an array through another GPU."""
    import jax
    import numpy as np

    host = np.asarray(value)
    host = host.astype(jax.dtypes.canonicalize_dtype(host.dtype), copy=False)
    arrays = []
    for device, index in sharding.addressable_devices_indices_map(host.shape).items():
        part = host[index]
        placed = jax.device_put(part, device)
        if verify and not np.array_equal(np.asarray(placed), part):
            raise RuntimeError(f"Host transfer mismatch on {device}, shape={host.shape}, dtype={host.dtype}")
        arrays.append(placed)
    return jax.make_array_from_single_device_arrays(host.shape, sharding, arrays)
