# SPDX-License-Identifier: Apache-2.0
"""Extract the calibrated episode's measured joint state, commands and lower-body pose."""

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.g1_storecups.prepare import JOINT_GROUPS, pack_joints


def extract(source: Path, output: Path) -> None:
    import pyarrow.parquet as pq

    meta = json.loads((source / "meta/info.json").read_text())
    if meta["fps"] != 30:
        raise ValueError("The calibrated episode requires 30 Hz StoreCups data")
    fields = ["episode_index", "length", "data/chunk_index", "data/file_index"]
    entries = pq.read_table(source / "meta/episodes", columns=fields, filters=[("episode_index", "=", 0)])
    if entries.num_rows != 1:
        raise ValueError("Expected exactly one metadata entry for episode 0")
    row = entries.to_pylist()[0]
    shard = source / meta["data_path"].format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
    columns = [f"{prefix}.{group}" for prefix in ("action", "observation.state") for group in JOINT_GROUPS]
    lower_key = "observation.state.lower_body"
    data = pq.read_table(shard, columns=["frame_index", lower_key, *columns], filters=[("episode_index", "=", 0)])
    data = data.sort_by("frame_index")
    if row["length"] != 993 or not np.array_equal(data["frame_index"].to_numpy(), np.arange(row["length"])):
        raise ValueError("Expected all 993 consecutive frames from the calibrated episode")
    lower = np.array(data[lower_key].to_pylist(), dtype=np.float32)
    if lower.shape != (row["length"], 15) or not np.isfinite(lower).all():
        raise ValueError("Invalid measured lower-body state")
    with output.open("xb") as stream:
        np.savez(
            stream, states=pack_joints(data, "observation.state"), actions=pack_joints(data, "action"), lower=lower
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    extract(arguments.source, arguments.output)
