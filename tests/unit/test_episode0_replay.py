# SPDX-License-Identifier: Apache-2.0
"""Exercise episode validation and the five-step policy cadence without an Isaac runtime."""

from itertools import islice
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from examples.g1_storecups_arena import episode0_replay as replay
from examples.g1_storecups_arena.episode0.profile import transform_rgb


def test_episode_inputs_preserve_reset_and_action_rows(tmp_path: Path) -> None:
    states = np.arange(48, dtype=np.float32).reshape(3, 16)
    path = tmp_path / "ep0.npz"
    np.savez(path, states=states, actions=states + 10, lower=states[:, :15])
    actual = replay.load_inputs(path)
    for values, expected in zip(actual, (states, states + 10, states[:, :15]), strict=True):
        np.testing.assert_array_equal(values, expected)
    np.savez(path, states=states, actions=states, lower=states[:1, :15])
    with pytest.raises(ValueError, match="lower body"):
        replay.load_inputs(path)
    states[2, 12] = np.nan
    np.savez(path, states=states, actions=states, lower=states[:, :15])
    with pytest.raises(ValueError, match="non-finite"):
        replay.load_inputs(path)


def test_policy_replans_from_current_calibrated_observation_every_five_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    env = object()
    ids = [1, 2]

    def observation(current_env: object, current_ids: list[int], rgb_transform: object) -> dict:
        assert current_env is env and current_ids == ids and rgb_transform is transform_rgb
        calls.append(len(calls))
        return {"count": calls[-1]}

    def infer(obs: dict) -> dict:
        rows = np.arange(12)[:, None] + obs["count"] * 100
        return {"actions": rows.repeat(16, axis=1)}

    monkeypatch.setattr(replay, "observation", observation)
    commands = np.stack(list(islice(replay.policy_actions(SimpleNamespace(infer=infer), env, ids), 7)))
    assert calls == [0, 1]
    assert commands.shape == (7, 16)
    np.testing.assert_array_equal(commands[:, 0], [0, 1, 2, 3, 4, 100, 101])
    short = SimpleNamespace(infer=lambda _: {"actions": np.zeros((4, 16))})
    with pytest.raises(ValueError, match="5 rows"):
        next(replay.policy_actions(short, env, ids))
