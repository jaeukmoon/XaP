from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import router_code_probe as probe


@pytest.mark.parametrize("split", list(probe.DATA))
@pytest.mark.parametrize("tolerant", [False, True])
def test_reference_programs_pass_and_idle_programs_fail(split, tolerant):
    cases = probe.cases(split)
    assert len(cases) == 40 and len({case["request"] for case in cases}) == 40
    for case in cases:
        result_type = probe.Result if tolerant else dict
        world = probe.World(case["objects"], result_type=result_type, **case["options"])
        assert probe.run_code(case["reference"], world, tolerant=tolerant)[0] is None, case["id"]
        assert case["check"](world), case["id"]
        idle = probe.World(case["objects"], **case["options"])
        probe.run_code("motion.where_are_arms()", idle)
        assert not case["check"](idle), case["id"]


def test_splits_share_no_request_or_object():
    dev, heldout = probe.cases("dev"), probe.cases("heldout")
    assert not {c["request"] for c in dev} & {c["request"] for c in heldout}
    assert not {n for c in dev for n in c["objects"]} & {n for c in heldout for n in c["objects"]}


def test_runtime_modes_and_forbidden_code():
    def run(code, tolerant):
        world = probe.World({"cup": (0.1, 0.1)}, result_type=probe.Result if tolerant else dict)
        return probe.run_code(code, world, tolerant=tolerant), world

    flat = 'r = perception.locate_object(name="cup")\ngrasp.pick_up(x=r["x"], y=r["y"])'
    assert "KeyError" in run(flat, False)[0][0]
    (error, _), world = run(flat, True)
    assert error is None and world.held["right"] == "cup"
    main = 'def main():\n    print("hi")\nif __name__ == "__main__":\n    main()\n    exit()\n    print("no")'
    assert "NameError" in run(main, False)[0][0]
    assert run(main, True)[0] == (None, ["hi"])
    assert run('stop("no cup")\nprint("no")', True)[0] == (None, ["stopped: no cup"])
    assert "import" in run("import os", True)[0][0]
    assert "while" in run("while True:\n    pass", True)[0][0]
    assert "hides the skills" in run("grasp = grasp.pick_up(x=0.1, y=0.1)", True)[0][0]
    assert "line 2" in run("a = 1\nb = a / 0", True)[0][0]
    assert "call budget" in run("for i in range(100):\n    motion.where_are_arms()", True)[0][0]


def test_reply_extraction():
    assert probe.extract("text\n```python\na = 1\n```\n", "fenced") == "a = 1\n"
    assert probe.extract("```python\na\n```\n```python\nb\n```", "fenced") is None
    assert probe.extract('{"tool": "run_cell", "args": {"code": "a = 1\\nb = 2"}}', "json") == "a = 1\nb = 2"
    assert probe.extract("no code here", "json") is None
