import json
from pathlib import Path

import pytest

from rsl.backends import FakeBackend
from rsl.loop import compare_checkpoints, learn
from rsl.native.cell import Finish, run_program
from rsl.reviewers import FunctionReviewer
from rsl.splits import load_split

ROOT = Path(__file__).resolve().parents[1]


def reach_tools(calls):
    def reach(robot, x, speed=1.0):
        calls.append(x)
        return {"ok": x == 2, "measured": {"next": 2}, "why": "checked" if x == 2 else "use next"}

    return {"motion.reach": reach}


def test_program_is_checked_before_anything_moves():
    calls = []
    tools = reach_tools(calls)
    for code in ("motion.reach(x=1)\nimport os", "motion.reach(x=1)\nwhile True:\n    pass",
                 "motion.reach(x=1)\nmotion = 3", "motion.reach(x=1)\nmotion.reach.__globals__",
                 "motion.reach(x=1)\nfrom math import pi", "motion.reach(x=1\n", ""):
        with pytest.raises((ValueError, SyntaxError)):
            run_program(None, code, tools)
    assert not calls


def test_program_reads_results_branches_loops_and_stops():
    calls = []
    code = ("# Plan: reach, then follow the measured value when it fails.\n"
            "import math\n"
            "first = motion.reach(1)\n"
            "if not first['ok']:\n"
            "    second = motion.reach(x=first['next'], speed=math.sqrt(4))\n"
            "    print(second['ok'], json.dumps(second['measured']))\n"
            "if __name__ == '__main__':\n"
            "    stop('finished early')\n"
            "motion.reach(x=9)\n")
    result = run_program(None, code, reach_tools(calls))
    assert calls == [1, 2] and result["ok"] and result["why"] == "checked"
    assert result["measured"]["printed"] == ['True {"next": 2}', "stopped: finished early"]
    assert [c["args"] for c in result["measured"]["calls"]] == [{"x": 1}, {"x": 2, "speed": 2.0}]


def test_program_errors_name_the_line_and_what_already_ran():
    calls = []
    tools = reach_tools(calls)
    result = run_program(None, "motion.reach(x=2)\nvalue = undefined_name + 1", tools)
    assert not result["ok"] and "NameError on line 2" in result["why"]
    assert "Already executed: motion.reach" in result["why"]
    wrong = run_program(None, "motion.reach(y=2)", tools)
    assert not wrong["ok"] and "expected motion.reach(x, speed=1.0)" in wrong["why"]
    assert "open" in run_program(None, "open('x')", tools)["why"]
    budget = run_program(None, "for i in range(50):\n    motion.reach(x=2)", tools, max_skill_calls=3)
    assert "more than 3 tool calls" in budget["why"] and len(budget["measured"]["calls"]) == 3
    assert "ran too long" in run_program(None, "for i in range(10**7):\n    pass", tools)["why"]
    with pytest.raises(Finish) as finish:
        run_program(None, "print('checked the last results')\ndone('reached')", tools)
    assert (finish.value.tool, finish.value.text) == ("done", "reached")
    unseen = run_program(None, "motion.reach(x=2)\ndone('reached')\nmotion.reach(x=3)", tools)
    assert unseen["ok"] and calls[-1] == 2 and "done() was ignored" in unseen["measured"]["printed"][-1]
    with pytest.raises(Finish):
        run_program(None, "motion.reach(x=2)\ngive_up('no tool fits')", tools)


def test_program_cut_off_by_the_episode_end_still_lists_what_ran():
    from rsl.native.robot import EpisodeEnded

    def step(robot, n):
        if n == 2:
            raise EpisodeEnded("ended without success")
        return {"ok": True, "measured": {"n": n}, "why": "stepped"}

    result = run_program(None, "for n in range(5):\n    print(tool.step(n=n)['n'])", {"tool.step": step})
    assert not result["ok"] and result["why"] == "episode ended: ended without success"
    assert [c["ok"] for c in result["measured"]["calls"]] == [True, True, None]
    assert result["measured"]["printed"] == ["0", "1"]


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
