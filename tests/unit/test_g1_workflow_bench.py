# SPDX-License-Identifier: Apache-2.0
"""Exercise the G1 bench orchestration without Docker, GPUs, or a trained model."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
from types import ModuleType

import pytest

from scripts.g1_storecups import workflow_bench


@pytest.fixture
def bench_module(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> ModuleType:
    monkeypatch.setattr(workflow_bench, "ROOT", tmp_path)
    monkeypatch.setattr(workflow_bench, "ASSETS", tmp_path / "assets")
    (tmp_path / "robot.usd").touch()
    return workflow_bench


def _config(port: int) -> dict:
    return {
        "name": "g1_dex1_storecups",
        "evaluator": "examples.g1_storecups_arena.evaluate",
        "control_hz": 30,
        "robot": "robot.usd",
        "image": "storecups:test",
        "gpu": 2,
        "policy_gpu": 3,
        "port": port,
        "seed": 51,
        "episodes": 2,
        "seconds": 1,
        "replan": 4,
        "launcher": "docker",
    }


def _executable(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n" + body)
    path.chmod(0o755)
    return path


@pytest.mark.parametrize(("complete", "inherit"), [(True, False), (True, True), (False, False)])
def test_bench_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bench_module: ModuleType, complete: bool, inherit: bool
) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    bench = _config(port)
    bench["layout"] = {"mode": "fixed"}
    if inherit:
        del bench["gpu"], bench["policy_gpu"]
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,0")
    policy_device = "2" if inherit else "3"
    python = _executable(
        tmp_path / "policy",
        """import http.server, os, sys
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'POLICY_DEVICE'
assert os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] == 'false'
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        assert self.path == '/healthz'
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b'OK\\n')
http.server.HTTPServer(('127.0.0.1', int(sys.argv[-1])), Handler).serve_forever()
""".replace("POLICY_DEVICE", policy_device),
    )
    _executable(
        tmp_path / "docker",
        """import json, pathlib, sys
args = sys.argv[1:]
assert args[args.index('--gpus') + 1] == 'device=2'
assert args[args.index('--seconds') + 1] == '1'
assert args[args.index('--replan') + 1] == '4'
assert args[args.index('--robot') + 1] == 'robot.usd'
out = pathlib.Path(next(v.removesuffix(':/results') for v in args if v.endswith(':/results'))) / 'rollout'
out.mkdir()
assert args[args.index('--layouts') + 1] == '/results/layouts.json'
layouts = json.loads((out.parent / 'layouts.json').read_text())
assert layouts['layout']['mode'] == 'fixed'
assert layouts['episodes'][0]['start_xy'] == layouts['episodes'][1]['start_xy']
seed = int(args[args.index('--seed') + 1])
count = int(args[args.index('--episodes') + 1])
"""
        + ("" if complete else "count -= 1\n")
        + """
(out/'results.json').write_text(json.dumps({'mode':'policy','episodes':[{'seed':seed+i} for i in range(count)]}))
""",
    )
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    out = tmp_path / "runs" / "step-10"

    if complete:
        bench_module.run_bench(bench, python, dict(os.environ), tmp_path, out)
        assert [row["seed"] for row in json.loads((out / "results.json").read_text())["episodes"]] == [51, 52]
    else:
        with pytest.raises(ValueError, match="Incomplete"):
            bench_module.run_bench(bench, python, dict(os.environ), tmp_path, out)
        assert not out.exists()
    assert out.with_name("step-10-arena.log").is_file()
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", port), timeout=1)


def test_occupied_port_stops_before_starting_policy(tmp_path: Path, bench_module: ModuleType) -> None:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(RuntimeError, match=f"port {port} is unavailable"):
            bench_module.run_bench(_config(port), Path("/no/python"), {}, tmp_path, tmp_path / "output")


def test_policy_crash_is_reported_without_waiting_for_timeout(bench_module: ModuleType, tmp_path: Path) -> None:
    with subprocess.Popen([sys.executable, "-c", "raise SystemExit(3)"]) as process:
        process.wait()
        with pytest.raises(RuntimeError, match="exited with code 3"):
            bench_module._wait_for_policy(process, 0, tmp_path / "policy.log")


@pytest.mark.parametrize(
    "evaluator, extra, expected",
    [
        (
            workflow_bench.STORECUPS_EVALUATOR,
            ["--record-frames"],
            ["--episodes", "2", "--seconds", "1", "--replan", "4", "--record-frames"],
        ),
        ("custom.evaluator", ["--mode", "demo"], ["--mode", "demo"]),
    ],
)
def test_recording_and_custom_evaluator_arguments(bench_module, tmp_path, evaluator, extra, expected) -> None:
    bench = dict(_config(8310), evaluator=evaluator)
    command = bench_module._docker_command(bench, tmp_path, "test", extra)
    assert command[command.index("--seed") + 2 :] == expected


@pytest.mark.parametrize("has_ngx", [True, False])
def test_local_driver_exposes_matching_ngx_soname(
    bench_module: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, has_ngx: bool
) -> None:
    driver = tmp_path / "driver-580.178.04"
    libdir = driver / "usr/lib/x86_64-linux-gnu"
    libdir.mkdir(parents=True)
    library = libdir / "libnvidia-ngx.so.580.178.04"
    (libdir / "libnvidia-ngx.so.580.196.07").touch()
    if has_ngx:
        library.touch()
    monkeypatch.setattr(bench_module, "_local_driver", lambda: driver)
    monkeypatch.setattr(bench_module, "_local_devices", lambda gpu: [tmp_path])
    command = bench_module._docker_command(dict(_config(8310), launcher="auto"), tmp_path, "test")
    mounts = [arg for arg in command if ":/usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1:" in arg]
    assert mounts == ([f"{library}:/usr/lib/x86_64-linux-gnu/libnvidia-ngx.so.1:ro"] if has_ngx else [])
