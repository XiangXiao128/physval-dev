# Copyright (c) 2026 VLA Post-Training Benchmark contributors.
# SPDX-License-Identifier: Apache-2.0
"""The two G1 CLI entry points and their sample configurations load on a CPU-only machine."""

from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.parametrize("entrypoint", ["workflow", "replay"])
def test_cli_config_loads_without_gpu_runtime(entrypoint: str) -> None:
    root = Path(__file__).resolve().parents[2]
    program = """
import importlib
import sys

module = importlib.import_module(sys.argv[1])
module.load_config(module.DEFAULT_CONFIG)
heavy = {"jax", "torch", "openpi", "isaaclab", "isaaclab_arena", "isaacsim", "omni"}
assert not (heavy & set(sys.modules)), heavy & set(sys.modules)
"""
    subprocess.run([sys.executable, "-c", program, f"scripts.g1_storecups.{entrypoint}"], check=True, cwd=root)
