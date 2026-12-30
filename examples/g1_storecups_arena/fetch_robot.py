# SPDX-License-Identifier: Apache-2.0
"""Download the official fixed-base G1-29 + Dex1 USD layers and verify LFS hashes."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import urlopen

REPO = "unitreerobotics/unitree_sim_isaaclab_usds"
REV = "7df6282bb9524d1bf2f846636e6e9d2f684bbbed"
FOLDER = "assets/robots/g1-29dof-dex1-base-fix-usd"
ROBOT = "g1_29dof_with_dex1_base_fix1.usd"


def fetch(destination: Path) -> None:
    url = f"https://huggingface.co/api/datasets/{REPO}/tree/{REV}/{FOLDER}?recursive=true"
    with urlopen(url, timeout=60) as response:
        entries = json.load(response)
    layers = [entry for entry in entries if entry["path"].endswith(".usd")]
    if not any(entry["path"] == f"{FOLDER}/{ROBOT}" for entry in layers):
        raise ValueError("Missing robot root layer")
    for entry in layers:
        path = destination / Path(entry["path"]).relative_to(FOLDER)
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REV}/{entry['path']}"
        with urlopen(url, timeout=120) as response:
            data = response.read()
        digest = hashlib.sha256(data).hexdigest()
        if len(data) != entry["size"] or ("lfs" in entry and digest != entry["lfs"]["oid"]):
            raise ValueError(f"Corrupt layer {path.name}")
        if "lfs" not in entry and hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != entry["oid"]:
            raise ValueError(f"Corrupt Git blob {path.name}")
        temporary = path.with_suffix(f".{os.getpid()}.part")
        temporary.write_bytes(data)
        temporary.replace(path)
        print(digest, path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    fetch(parser.parse_args().destination)
