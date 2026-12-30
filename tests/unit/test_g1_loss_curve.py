# SPDX-License-Identifier: Apache-2.0
"""Verify that the report plots the logged losses and rejects invalid input."""

import json
from pathlib import Path
import xml.etree.ElementTree as ET

import pytest


@pytest.mark.parametrize("losses", [[0.12], [0.07, 0.07], [0.12, 0.08, 0.13]])
def test_plots_each_logged_update(tmp_path: Path, losses: list[float]) -> None:
    from scripts.g1_storecups.loss_curve import write_loss_curve

    steps = range(301, 301 + len(losses))
    records = [json.dumps({"step": step, "loss": loss}) for step, loss in zip(steps, losses, strict=True)]
    (tmp_path / "steps.jsonl").write_text("\n".join(records) + "\n")
    path = write_loss_curve(tmp_path)
    assert path == tmp_path / "training-loss.svg"

    svg = ET.parse(path).getroot()
    labels = {text.text for text in svg.findall(".//{*}text")}
    assert {"Training step", "Training loss", str(steps[0])} <= labels
    trace = svg.find(".//*[@id='training-loss']/{*}path")
    vertices = trace.attrib["d"].split()
    assert len(vertices) == 3 * len(losses)
    xs = [float(x) for x in vertices[1::3]]
    ys = [float(y) for y in vertices[2::3]]
    assert xs == sorted(set(xs))
    if len(losses) == 1:
        assert svg.find(".//*[@id='training-loss']//{*}use") is not None
    elif len(losses) == 2:
        assert ys[0] == ys[1]
    else:
        assert ys[2] < ys[0] < ys[1]


@pytest.mark.parametrize(
    "log",
    [
        "",
        "bad JSON",
        '{"step": 1}',
        '{"step": 1, "loss": true}',
        '{"step": 1, "loss": NaN}',
        '{"step": 4, "loss": 0.1}\n{"step": 3, "loss": 0.2}',
    ],
)
def test_bad_log_preserves_prior_chart(tmp_path: Path, log: str) -> None:
    from scripts.g1_storecups.loss_curve import write_loss_curve

    chart = tmp_path / "training-loss.svg"
    chart.write_bytes(b"previous chart")
    (tmp_path / "steps.jsonl").write_text(log)
    with pytest.raises(ValueError, match="steps.jsonl"):
        write_loss_curve(tmp_path)
    assert chart.read_bytes() == b"previous chart"
