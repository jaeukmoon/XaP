import json
from pathlib import Path

import pytest

from rsl.backends import FakeBackend
from rsl.loop import compare_checkpoints, learn
from rsl.native.cell import run_cell
from rsl.reviewers import FunctionReviewer
from rsl.splits import load_split

ROOT = Path(__file__).resolve().parents[1]


def test_cell_checks_all_calls_before_moving_and_can_revise():
    calls = []

    def reach(robot, x):
        calls.append(x)
        return {"ok": x == 2, "measured": {"next": 2}, "why": "checked"}

    tools = {"motion.reach": reach}
    with pytest.raises(ValueError):
        run_cell(None, 'motion.reach(x=1)\nopen("path")', tools)
    assert not calls
    result = run_cell(None, 'motion.reach(x=1)\nif not ok: motion.reach(x=measured["next"])', tools)
    assert result["ok"] and calls == [1, 2]


def test_first_exposure_precedes_review_and_uses_only_next_task(tmp_path):
    split = load_split(ROOT / "splits/agentic-v2.yaml")
    reviewed = []

    def review(workdir, packet, tasks):
        reviewed.append(tuple(tasks))
        assert "before_practice" not in packet and "zero_task_baseline" not in packet

    backend = FakeBackend(lambda t, ws: False)
    learn(split, ROOT / "seeds/task-naive", tmp_path / "run", backend, [FunctionReviewer("test", review)],
          iterations=2, sequential=True)
    assert reviewed == [tuple(split.train[:1]), tuple(split.train[:2])]
    assert [c[0] for c in backend.calls] == [(split.train[0],)] * 2 + [(split.train[1],)] * 3
    for label in ("before_practice", "zero_task_baseline"):
        scores = json.loads((tmp_path / "run/iterations/k001" / label / "scores.json").read_text())
        assert [r["layout"] for r in scores] == list(range(10, 15))


def test_task_count_checkpoints_are_paired_and_ignore_rejected_revisions(tmp_path):
    split = load_split(ROOT / "splits/agentic-v2.yaml")
    run = tmp_path / "run"
    seed = ROOT / "seeds/task-naive"
    backend = FakeBackend(lambda task, lib: (lib / "harness/acquired.md").exists())

    def review(folder, packet, seen):
        if len(seen) == 13:
            (folder / "harness/acquired.md").write_text("A new generic skill.")

    learn(split, seed, run, backend, [FunctionReviewer("fixture", review)], iterations=24, sequential=True)
    assert not any(set(tasks) & set(split.test) for tasks, *_ in backend.calls)
    for n in (0, 12, 24):
        folder = run / "checkpoints" / f"after_{n}_tasks"
        assert json.loads((folder / "checkpoint.json").read_text())["tasks_seen"] == split.train[:n]
        assert (folder / "library/harness/acquired.md").exists() == (n == 24)
    result = compare_checkpoints(split, run, tmp_path / "test", backend)
    assert result["successes"] == {"0": 0, "12": 0, "24": 100}
    assert result["paired_changes"]["12_to_24"]["gains"] == 100
    (run / "checkpoints/after_0_tasks/library/harness/ROUTER.md").write_text("changed")
    with pytest.raises(ValueError, match="provenance"):
        compare_checkpoints(split, run, tmp_path / "changed", backend)
