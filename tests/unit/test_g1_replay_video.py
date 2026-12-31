# SPDX-License-Identifier: Apache-2.0
"""Check seed selection for paired recordings and the timeline after early success."""

import json
from pathlib import Path

import pytest
import yaml

from examples.g1_storecups_arena.episode0.layouts import make_plan
from examples.g1_storecups_arena import serve
from scripts.g1_storecups import replay, replay_video, workflow_bench, workflow_train


@pytest.mark.parametrize("selection", [None, ["c"], ["c", "a"]])
def test_record_uses_saved_layout_and_reports_rerun_outcomes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, selection
) -> None:
    config = replay.load_config(replay.DEFAULT_CONFIG)
    config["checkpoints"] = [{"name": name, "path": name} for name in "abc"]
    bench = config["bench"]
    bench.update(seed=12, episodes=2, seconds=1)
    plan = make_plan(bench["layout"], 12, 2)
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    (tmp_path / "layouts.json").write_text(json.dumps(plan))
    result = {
        "mode": "policy",
        "scene": plan["scene"],
        "object_order": plan["object_order"],
        "success_rate": 0,
        "episodes": [dict(row, success=False, steps=30) for row in plan["episodes"]],
    }
    for index in (1, 2, 3):
        directory = tmp_path / f"bench/checkpoint-{index}"
        directory.mkdir(parents=True)
        (directory / "results.json").write_text(json.dumps(result))

    monkeypatch.setattr(serve, "inference_checkpoint", lambda path, stats: path)
    monkeypatch.setattr(workflow_train, "openpi_runtime", lambda *a, **kw: (Path("/python"), {}))
    monkeypatch.setattr(replay_video.subprocess, "run", lambda *a, **kw: None)

    def fake_run(bench, python, env, checkpoint, target, evaluator_args, layouts_path, base_norm_stats):
        assert bench["seed"] == 13 and bench["episodes"] == 1
        assert evaluator_args == ["--record-frames"]
        assert json.loads(layouts_path.read_text()) == dict(plan, episodes=plan["episodes"][1:])
        target.mkdir()
        row = dict(plan["episodes"][1], success=True, steps=5)
        (target / "results.json").write_text(json.dumps(dict(result, episodes=[row], success_rate=1)))

    monkeypatch.setattr(workflow_bench, "run_bench", fake_run)
    output = tmp_path / "video"
    with pytest.raises(ValueError, match="seed"):
        replay_video.record(tmp_path, 11, output)
    assert not output.exists()
    with pytest.raises(ValueError, match="names"):
        replay_video.record(tmp_path, 13, output, ["missing"])
    assert replay_video.record(tmp_path, 13, output, selection).parent == output
    assert [e["name"] for e in json.loads((output / "comparison.json").read_text())["checkpoints"]] == (
        selection or list("abc")
    )
    for side in json.loads((output / "comparison.json").read_text())["checkpoints"]:
        assert not side["original"]["success"] and side["recorded"]["success"]


@pytest.mark.parametrize("counts, size", [((5,), (640, 796)), ((1, 5), (1288, 796)), ((1, 5, 5), (1288, 1592))])
def test_compose_holds_shorter_rollout_to_shared_end(tmp_path: Path, counts, size) -> None:
    av = pytest.importorskip("av")
    from PIL import Image

    policies = []
    for i, steps in enumerate(counts, 1):
        frames = tmp_path / f"checkpoint-{i}/frames"
        frames.mkdir(parents=True)
        for step in range(0, steps, 2):
            Image.new("RGB", (640, 720), (60 * i, 32 * step, 0)).save(frames / f"{step:04}.jpg")
        policies.append({"name": f"step-{i}", "recorded": {"steps": steps, "success": i == 1}})
    (tmp_path / "comparison.json").write_text(json.dumps({"seed": 1, "control_hz": 30, "checkpoints": policies}))
    with av.open(str(replay_video.compose(tmp_path))) as video:
        stream = video.streams.video[0]
        assert stream.frames == 3 and stream.average_rate == 15 and stream.codec_context.name == "h264"
        frames = [frame.to_image() for frame in video.decode(stream)]
    assert frames[-1].size == size
    if len(counts) > 1:
        assert frames[-1].getpixel((300, 100))[1] < 8
        assert frames[-1].getpixel((900, 100))[1] > 120
    if len(counts) == 3:
        assert frames[-1].getpixel((300, 896))[1] > 120
    (tmp_path / "checkpoint-1/frames/0998.jpg").touch()
    with pytest.raises(ValueError, match="pre-action"):
        replay_video.compose(tmp_path)
