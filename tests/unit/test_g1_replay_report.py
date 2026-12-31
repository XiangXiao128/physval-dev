# SPDX-License-Identifier: Apache-2.0
"""Verify paired and single-checkpoint closed-loop reports from real rollout schemas."""

import json
from pathlib import Path

import pytest


@pytest.fixture
def experiment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[dict, Path]:
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]))
    cfg = {
        "bench": {
            "name": "StoreCups",
            "evaluator": "examples.g1_storecups_arena.evaluate",
            "seed": 42,
            "seconds": 2,
            "control_hz": 30,
            "replan": 5,
            "episodes": 3,
        },
        "checkpoints": [
            {"name": "旧|模型", "path": "checkpoints/step 300"},
            {"name": "新`模型", "path": "checkpoints/10000"},
        ],
    }
    (tmp_path / "config.yaml").touch()
    for index, flags in enumerate(([True, False, False], [False, True, True]), start=1):
        path = tmp_path / f"bench/checkpoint-{index}/results.json"
        path.parent.mkdir(parents=True)
        rows = [
            {"seed": seed, "success": success, "steps": 19 if success else 60, "start_xy": [[seed, 1], [2, 3], [4, 5]]}
            for seed, success in zip(range(42, 45), flags, strict=True)
        ]
        path.write_text(json.dumps({"mode": "policy", "success_rate": sum(flags) / 3, "episodes": rows}))
    return cfg, tmp_path


def test_paired_report_checks_and_explains_model_outcomes(experiment: tuple[dict, Path]) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    report = write_replay_report(cfg, run).read_text()
    for fragment in (
        r"旧\|模型",
        "新`模型",
        "checkpoints/step 300",
        "1/3",
        "2/3",
        "+33.3 个百分点",
        "成功的场景有 2 个",
        "成功的场景有 1 个",
        "| 42 | 成功（19 步） | 超时（60 步） |",
        "| 43 | 超时（60 步） | 成功（19 步） |",
        "bench/checkpoint-2/results.json",
        "(config.yaml)",
    ):
        assert fragment in report
    html = (run / "REPORT.html").read_text()
    assert html.count("<table>") == 2
    for fragment in ("旧|模型", "新`模型", "+33.3 个百分点", 'href="bench/checkpoint-2/results.json"'):
        assert fragment in html


def test_single_checkpoint_report(experiment: tuple[dict, Path]) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    cfg["checkpoints"][0]["name"] = "<script>alert(1)</script>"
    cfg["checkpoints"].pop()
    (run / "bench/checkpoint-2/results.json").unlink()
    report = write_replay_report(cfg, run).read_text()
    assert "1/3" in report
    assert "| 42 | 成功（19 步） |" in report
    assert "个百分点" not in report
    html = (run / "REPORT.html").read_text()
    assert "&lt;script&gt;" in html and "<script>" not in html


@pytest.mark.parametrize("defect", ["different_layout", "seed_order", "hold", "failed_early", "bad_rate", "partial"])
def test_invalid_results_do_not_publish_report(experiment: tuple[dict, Path], defect: str) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    source = run / "bench/checkpoint-2/results.json"
    data = json.loads(source.read_text())
    if defect == "different_layout":
        data["episodes"][-1]["start_xy"][0][1] += 0.1
    elif defect == "seed_order":
        data["episodes"].reverse()
    elif defect == "hold":
        data["mode"] = "hold"
    elif defect == "failed_early":
        data["episodes"][0]["steps"] = 5
    elif defect == "bad_rate":
        data["success_rate"] = 0
    else:
        data["episodes"].pop()
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        write_replay_report(cfg, run)
    assert not (run / "REPORT.md").exists()
    assert not (run / "REPORT.html").exists()


def configure_four_object_results(config: dict, run: Path, mode: str) -> dict:
    import struct

    from examples.g1_storecups_arena.episode0.layouts import make_plan

    bench = config["bench"]
    bench["layout"] = {"mode": mode}
    manifest = make_plan(bench["layout"], bench["seed"], bench["episodes"])
    (run / "layouts.json").write_text(json.dumps(manifest))
    for source in sorted((run / "bench").glob("*/results.json")):
        result = json.loads(source.read_text())
        result.update(scene=manifest["scene"], object_order=manifest["object_order"])
        for row, planned in zip(result["episodes"], manifest["episodes"], strict=True):
            row["start_xy"] = [[struct.unpack("f", struct.pack("f", v))[0] for v in xy] for xy in planned["start_xy"]]
        source.write_text(json.dumps(result))
    return manifest


@pytest.mark.parametrize("mode", ["fixed", "random"])
def test_paired_calibrated_scene_report(experiment: tuple[dict, Path], mode: str) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    config, run = experiment
    plan = configure_four_object_results(config, run, mode)
    text = write_replay_report(config, run).read_text()
    assert plan["scene"] in text and "(layouts.json)" in text and "(config.yaml)" in text
    assert ("固定布局" if mode == "fixed" else "随机布局") in text
    assert "| 种子 | 杯 A | 杯 B | 杯 C | 杯架 |" in text
    x, y = plan["episodes"][0]["start_xy"][2]
    assert f"({x:.4f}, {y:.4f})" in text
    assert "+33.3 个百分点" in text


@pytest.mark.parametrize(
    "defect",
    [
        "no_manifest",
        "bad_manifest_seed",
        "bad_manifest_scene",
        "bad_manifest_order",
        "bad_manifest_xy",
        "config_layout",
        "no_scene",
        "unknown_scene",
        "no_order",
        "bad_order",
        "third_cup",
        "both_resets",
        "wrong_seed",
    ],
)
def test_rejects_unpaired_or_mislabelled_three_cup_results(experiment: tuple[dict, Path], defect: str) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    plan = configure_four_object_results(cfg, run, "random")
    manifest = run / "layouts.json"
    if defect == "no_manifest":
        manifest.unlink()
    elif defect.startswith("bad_manifest"):
        if defect == "bad_manifest_seed":
            plan["episodes"][-1]["seed"] += 1
        elif defect == "bad_manifest_scene":
            plan["scene"] = "different_scene"
        elif defect == "bad_manifest_order":
            plan["object_order"].reverse()
        else:
            plan["episodes"][1]["start_xy"][2][0] += 0.01
        manifest.write_text(json.dumps(plan))
    elif defect == "config_layout":
        cfg["bench"]["layout"]["mode"] = "fixed"
    else:
        paths = sorted((run / "bench").glob("*/results.json"))
        for path in (paths if defect == "both_resets" else paths[1:]):
            result = json.loads(path.read_text())
            if defect == "no_scene":
                del result["scene"]
            elif defect == "unknown_scene":
                result["scene"] += "_other"
            elif defect == "no_order":
                del result["object_order"]
            elif defect == "bad_order":
                result["object_order"][2:] = ["rack", "cup_c"]
            elif defect == "third_cup":
                result["episodes"][0]["start_xy"].pop(2)
            elif defect == "wrong_seed":
                result["episodes"].reverse()
            else:
                result["episodes"][0]["start_xy"][2][1] += 0.001
            path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        write_replay_report(cfg, run)
    assert not (run / "REPORT.md").exists()


def test_unversioned_archives_and_custom_evaluators(experiment: tuple[dict, Path]) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    assert "历史两杯一架" in write_replay_report(cfg, run).read_text()
    for source in (run / "bench").glob("*/results.json"):
        result = json.loads(source.read_text())
        for row in result["episodes"]:
            row["start_xy"].append([0.3, -0.1])
        source.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        write_replay_report(cfg, run)
    cfg["bench"]["evaluator"] = "third_party.evaluator"
    report = write_replay_report(cfg, run).read_text()
    assert "历史两杯" not in report and "layouts.json" not in report and "2/3" in report


def test_new_config_cannot_publish_legacy_results(experiment: tuple[dict, Path]) -> None:
    from scripts.g1_storecups.replay_report import write_replay_report

    cfg, run = experiment
    cfg["bench"]["layout"] = {"mode": "fixed"}
    with pytest.raises(ValueError, match="layouts.json"):
        write_replay_report(cfg, run)
