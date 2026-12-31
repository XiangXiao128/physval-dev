# SPDX-License-Identifier: Apache-2.0
"""Run one StoreCups checkpoint against the configured IsaacLab-Arena scene."""

from __future__ import annotations

import fcntl
import http.client
import json
import os
import shutil
from pathlib import Path
import socket
import subprocess
import tempfile
import time
from typing import Any
import uuid

from examples.g1_storecups_arena.episode0.layouts import make_plan

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "artifacts/storecups-arena"
STORECUPS_EVALUATOR = "examples.g1_storecups_arena.evaluate"


def _local_driver() -> Path | None:
    version = Path("/sys/module/nvidia/version")
    if version.is_file():
        driver = ASSETS / f"driver-{version.read_text().strip()}"
        if (driver / "usr/lib/x86_64-linux-gnu/libcuda.so.1").is_file():
            return driver
    return None


def _local_devices(gpu: int | str) -> list[Path]:
    for info in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
        minor = fields.get("Device Minor", "").strip()
        device_uuid = fields.get("GPU UUID", "").strip()
        if minor == str(gpu) or (str(gpu).startswith("GPU-") and device_uuid.startswith(str(gpu))):
            by_path = Path("/dev/dri/by-path")
            card = (by_path / f"pci-{info.parent.name}-card").resolve(strict=True)
            render = (by_path / f"pci-{info.parent.name}-render").resolve(strict=True)
            return [
                Path(f"/dev/nvidia{minor}"),
                Path("/dev/nvidiactl"),
                Path("/dev/nvidia-uvm"),
                Path("/dev/nvidia-modeset"),
                card,
                render,
            ]
    raise ValueError(f"Cannot find the NVIDIA PCI device for simulator GPU {gpu}")


def _docker_command(
    bench: dict[str, Any], mount: Path, name: str, evaluator_args: list[str] | None = None
) -> list[str]:
    mode = bench["launcher"]
    if mode not in ("auto", "docker", "local_driver"):
        raise ValueError(f"Unknown Arena launcher: {mode}")
    robot = (ROOT / bench["robot"]).resolve(strict=True).relative_to(ROOT)
    driver = None if mode == "docker" else _local_driver()
    if mode == "local_driver" and driver is None:
        raise FileNotFoundError("Missing local simulator driver libraries matching the loaded NVIDIA kernel module")
    args = [
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--network",
        "host",
        "--shm-size=4g",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "--group-add",
        "isaac-sim",
        "-e",
        "ACCEPT_EULA=Y",
    ]
    if driver is None:
        args += ["--gpus", f"device={bench['gpu']}", "-e", "NVIDIA_DRIVER_CAPABILITIES=all", "-e", "HOME=/tmp"]
    else:
        devices = _local_devices(bench["gpu"])
        args += [
            "--runtime=runc",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "-e",
            "HOME=/simhome",
            "-e",
            "LD_LIBRARY_PATH=/driver/usr/lib/x86_64-linux-gnu",
            "-v",
            f"{driver}:/driver:ro",
            "--group-add",
            str(devices[-1].stat().st_gid),
        ]
        # Extracted drivers may lack the SONAME symlink Kit uses to load NGX.
        version = driver.name.removeprefix("driver-")
        ngx = driver / "usr/lib/x86_64-linux-gnu" / f"libnvidia-ngx.so.{version}"
        if ngx.is_file():
            args += ["-v", f"{ngx}:/usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1:ro"]
        args.extend(f"--device={d}" for d in devices)
        for directory, target in (("kit-home", "/simhome"), ("kit-cache", "/isaac-sim/kit/cache")):
            cache = ASSETS / directory
            cache.mkdir(parents=True, exist_ok=True)
            args += ["-v", f"{cache}:{target}"]
    args += [
        "-v",
        f"{ROOT}:/benchmark:ro",
        "-v",
        f"{mount}:/results",
        "-w",
        "/benchmark",
        "-e",
        "ISAAC_PATH=/isaac-sim",
        "-e",
        "CARB_APP_PATH=/isaac-sim/kit",
        "-e",
        "EXP_PATH=/isaac-sim/apps",
        "--entrypoint",
        "/workspaces/isaaclab_arena/submodules/IsaacLab/isaaclab.sh",
        bench["image"],
        "-p",
        "-m",
        bench["evaluator"],
        "--robot",
        str(robot),
        "--host",
        "127.0.0.1",
        "--output",
        "/results/rollout",
    ]
    keys = ["port", "seed"]
    if evaluator_args is None or bench["evaluator"] == STORECUPS_EVALUATOR:
        keys.extend(("episodes", "seconds", "replan"))
    for key in keys:
        args += [f"--{key}", str(bench[key])]
    return args + (evaluator_args or [])


def _wait_for_policy(process: subprocess.Popen, port: int, log: Path, timeout: float = 600) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Policy process exited with code {process.returncode}. See {log}")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            connection.request("GET", "/healthz")
            response = connection.getresponse()
            if response.status == 200 and response.read(10).strip() == b"OK":
                return
        except (OSError, http.client.HTTPException):
            pass
        finally:
            connection.close()
        time.sleep(1)
    raise TimeoutError(f"Policy on port {port} did not become ready in {timeout:g}s. See {log}")


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def run_bench(
    bench: dict,
    python: Path,
    env: dict[str, str],
    checkpoint: Path,
    output: Path,
    *,
    evaluator_args: list[str] | None = None,
    layouts_path: Path | None = None,
    base_norm_stats: Path | None = None,
) -> None:
    """Start a private policy server and publish a completed rollout directory atomically."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    first_visible = env.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0].strip()
    bench = {"gpu": first_visible, "policy_gpu": first_visible, **bench}
    port = bench["port"]
    name = f"storecups-{uuid.uuid4().hex}"
    ASSETS.mkdir(parents=True, exist_ok=True)
    policy_log = output.with_name(f"{output.name}-policy.log")
    sim_log = output.with_name(f"{output.name}-arena.log")
    with (ASSETS / f".policy-{port}.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=output.parent) as staging:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with socket.socket() as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(("127.0.0.1", port))
        except OSError as exc:
            raise RuntimeError(f"Policy port {port} is unavailable: {exc}") from exc
        mount = Path(staging).resolve()
        command = _docker_command(bench, mount, name, evaluator_args)
        if bench["evaluator"] == STORECUPS_EVALUATOR and (layouts_path is not None or "layout" in bench):
            manifest = mount / "layouts.json"
            if layouts_path is None:
                plan = make_plan(bench["layout"], bench["seed"], bench["episodes"])
                manifest.write_text(json.dumps(plan, allow_nan=False))
            else:
                shutil.copyfile(layouts_path, manifest)
            command.extend(["--layouts", "/results/layouts.json"])
        with policy_log.open("w") as logger, sim_log.open("w") as sim_logger:
            server = subprocess.Popen(
                [
                    str(python),
                    "-u",
                    "-m",
                    "examples.g1_storecups_arena.serve",
                    str(checkpoint),
                    "--port",
                    str(port),
                    *(["--base-norm-stats", str(base_norm_stats)] if base_norm_stats else []),
                ],
                cwd=ROOT,
                env={**env, "CUDA_VISIBLE_DEVICES": str(bench["policy_gpu"]), "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
                stdout=logger,
                stderr=subprocess.STDOUT,
            )
            try:
                _wait_for_policy(server, port, policy_log)
                simulator = subprocess.Popen(command, cwd=ROOT, stdout=sim_logger, stderr=subprocess.STDOUT)
                try:
                    while simulator.poll() is None:
                        if server.poll() is not None:
                            raise RuntimeError(f"Policy exited during the simulation. See {policy_log}")
                        try:
                            simulator.wait(timeout=2)
                        except subprocess.TimeoutExpired:
                            continue
                    if simulator.returncode:
                        raise RuntimeError(f"Arena exited with code {simulator.returncode}. See {sim_log}")
                finally:
                    if simulator.poll() is None:
                        _stop(simulator)
                        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False, timeout=30)
            finally:
                _stop(server)
        rollout = mount / "rollout"
        results = json.loads((rollout / "results.json").read_text())
        seeds = list(range(bench["seed"], bench["seed"] + bench["episodes"]))
        if results["mode"] != "policy" or [row["seed"] for row in results["episodes"]] != seeds:
            raise ValueError(f"Incomplete Arena result. See {sim_log}")
        rollout.rename(output)


def evaluate_checkpoints(entries: list[dict], bench: dict, python: Path, env: dict[str, str], run: Path) -> None:
    from examples.g1_storecups_arena.serve import resolve_policy

    policies = [resolve_policy(entry) for entry in entries]
    for index, (entry, (checkpoint, stats)) in enumerate(zip(entries, policies, strict=True), 1):
        print(f"Running checkpoint {index}/{len(entries)}: {entry['name']} ({checkpoint})", flush=True)
        run_bench(
            bench,
            python,
            env,
            checkpoint,
            run / f"bench/checkpoint-{index}",
            layouts_path=run / "layouts.json",
            base_norm_stats=stats,
        )
