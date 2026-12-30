# SPDX-License-Identifier: Apache-2.0
"""Render the StoreCups training log for inclusion in the Markdown assessment."""

import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile


def write_loss_curve(training_dir: Path) -> Path:
    """Plot every logged training update against its original step number."""
    source = training_dir / "steps.jsonl"
    steps: list[int] = []
    losses: list[float] = []
    with source.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                record = json.loads(line)
                step, loss = record["step"], record["loss"]
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"{source}:{line_number}: expected a JSON record containing step and loss") from exc
            if type(step) is not int or step < 1 or (steps and step <= steps[-1]):
                raise ValueError(f"{source}:{line_number}: expected increasing positive training steps")
            if type(loss) not in (int, float) or not math.isfinite(loss):
                raise ValueError(f"{source}:{line_number}: expected a finite numeric loss")
            steps.append(step)
            losses.append(loss)
    if not steps:
        raise ValueError(f"{source}: no training updates")

    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    destination = training_dir / "training-loss.svg"
    with rc_context({"svg.fonttype": "none", "path.simplify": False}):
        figure = Figure(figsize=(8, 3.5), layout="constrained")
        axis = figure.subplots()
        axis.plot(
            steps, losses, color="#115d84", linewidth=1.2, marker="o" if len(steps) == 1 else None, gid="training-loss"
        )
        axis.set(xlabel="Training step", ylabel="Training loss", axisbelow=True)
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#dce3e7")
        axis.ticklabel_format(axis="x", style="plain", useOffset=False)
        if len(steps) <= 4:
            axis.set_xticks(steps)
        else:
            axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        with NamedTemporaryFile(dir=training_dir, delete_on_close=False) as tmp:
            figure.savefig(tmp, format="svg", metadata={"Date": None})
            tmp.close()
            Path(tmp.name).replace(destination)
    return destination
