import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import router_code_probe as probe
from rsl.native.program import ScriptedRouter, parse_call, prompt_parts, run_episode


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    return probe.build_workspace(probe.WORLD / "router_texts" / "plain.md", tmp_path_factory.mktemp("probe") / "ws")


@pytest.mark.parametrize("split", list(probe.DATA))
def test_reference_programs_pass_and_idle_programs_fail(split, workspace):
    cases = probe.cases(split)
    assert len(cases) == 40 and len({case["request"] for case in cases}) == 40
    for case in cases:
        result, world = probe.run_reference(case, workspace)
        assert "your program stopped" not in result["why"] and world.success, case["id"]
        idle = probe.World(case["objects"], check=case["check"], **case["options"])
        idle.where_are_arms()
        assert not idle.success, case["id"]


def test_splits_share_no_request_or_object():
    splits = [probe.cases(name) for name in probe.DATA]
    for i, one in enumerate(splits):
        for other in splits[i + 1:]:
            assert not {c["request"] for c in one} & {c["request"] for c in other}
            assert not {n for c in one for n in c["objects"]} & {n for c in other for n in c["objects"]}


def test_probe_prompt_is_the_real_router_prompt(workspace):
    _, tools, _, system = prompt_parts(workspace, "probe")
    assert set(tools) == {"perception.locate_object", "grasp.pick_up", "motion.move_arm_to", "motion.move_arm_by",
                          "motion.open_gripper", "motion.where_are_arms"}
    assert "- grasp.pick_up(x, y, arm='right', height_adjust_m=0.0): Grasp and lift at (x, y)." in system
    assert "The table surface is z=0.765" in system and "# How to reply" in system
    assert system.endswith("- Never assign a value to these names: done, give_up, grasp, motion, perception, stop.")
    assert (probe.WORLD / "router_texts" / "plain.md").read_text(encoding="utf-8").strip() in system


def test_case_runs_as_an_episode_and_stops_at_success(workspace, tmp_path):
    case = next(c for c in probe.cases("practice") if c["id"] == "branch1")  # the first pickup fails once
    wrong = "```python\nmotion.where_are_arms()\n```"
    right = f"```python\n{case['reference']}```"
    world = probe.World(case["objects"], instruction=case["request"], check=case["check"], **case["options"])
    router = ScriptedRouter([parse_call(wrong), parse_call(right), parse_call(wrong)])
    episode = run_episode(world, workspace, "probe", router, tmp_path / "log.jsonl", max_calls=3)
    turns = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert episode["outcome"] == "native success" and len(turns) == 2 and world.success
    assert probe.first_outcome(turns[0], False) == "wrong result"
    assert [c["skill"] for c in turns[1]["result"]["measured"]["calls"]] == [
        "perception.locate_object", "grasp.pick_up", "grasp.pick_up"]
    broken = {"call": {"tool": "run_program"}, "result": {"why": "your program stopped: KeyError on line 2: 'x'"}}
    assert probe.first_outcome(broken, False) == "KeyError"
