"""The pre-provided skill seed: sub-goal skills rewritten from outside sources for camera-only sensing."""
import ast
import importlib
import json
import math
from pathlib import Path
import re

import numpy as np
import pytest

from rsl.library import check, router_tools
from rsl.native.cell import check as check_program
from rsl.native.program import load_skills
from rsl.splits import load_split

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "seeds/provided-skills"
TOOLS = ["check.holding", "check.placed", "manipulate.home", "manipulate.pick_up", "manipulate.place_on",
         "manipulate.put_in", "measure.locate", "robot_io.arm_state", "robot_io.inspect_view", "robot_io.move_arm",
         "robot_io.set_gripper"]


class Bench:
    """Things on a table, two arms and a vision model that points through the library's own camera model."""

    def __init__(self, things, long_side=None):
        self.things = {name: np.array(xyz, float) for name, xyz in things.items()}
        self.long_side = long_side or {}                       # name -> (length m, direction degrees in the table plane)
        self.poses = {"left": ([-0.2995, -0.3523, 0.9215], [0.70711, 0, 0, 0.70711]),
                      "right": ([0.3005, -0.3523, 0.9215], [0.70711, 0, 0, 0.70711])}
        self.gap = {"left": 1.0, "right": 1.0}
        self.held = {"left": None, "right": None}
        self.asked, self.moves = [], []
        self.vlm = self.answer

    # ---- the public robot interface the skills use --------------------------------------------
    def pose(self, arm):
        position, wxyz = self.poses[arm]
        return np.asarray(position, float), np.asarray(wxyz, float)

    def opening(self, arm):
        return self.gap[arm]

    def images(self):
        return {name: np.zeros((480, 640, 3), np.uint8) for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")}

    def png(self, camera="cam_high"):
        return b"camera:" + camera.encode()

    def _grasp_point(self, arm):
        return np.asarray(self.robot_io.arm_state(self, arm)["measured"]["position"])

    def move_eef(self, arm, position, quaternion_wxyz=None, gripper_closed=None, tolerance_m=0.005):
        wxyz = self.poses[arm][1] if quaternion_wxyz is None else list(quaternion_wxyz)
        position = list(position)
        self.moves.append((arm, [round(v, 3) for v in position]))
        self.poses[arm] = (position, wxyz)
        at = self._grasp_point(arm)
        short = max(0.0, 0.77 - at[2])                          # the fingers cannot go below the table
        self.poses[arm] = ([position[0], position[1], position[2] + short], wxyz)
        if gripper_closed is False:
            self.gap[arm], self.held[arm] = 1.0, None
        if self.held[arm]:
            self.things[self.held[arm]] = self._grasp_point(arm)
        return {"ok": short <= tolerance_m, "measured": {"error_m": round(short, 4), "position": self.poses[arm][0]},
                "why": "reached" if short <= tolerance_m else "stopped short"}

    def set_gripper(self, arm, closed):
        if not closed:
            self.gap[arm], self.held[arm] = 1.0, None
        else:
            at = self._grasp_point(arm)
            near = [n for n, p in self.things.items() if np.linalg.norm(p - at) < 0.03]
            self.held[arm] = near[0] if near else None
            self.gap[arm] = 0.3 if near else 0.0
        return {"ok": True, "measured": {"opening": self.gap[arm]}, "why": "gripper command held"}

    # ---- the scripted vision model -------------------------------------------------------------
    def _pixel(self, camera, xyz):
        seen = self.camera_calibration._world_to_pixel(self, camera, *[float(v) for v in xyz])
        if not (seen["ok"] and seen["measured"]["in_view"]):
            return None
        return [round(seen["measured"]["u"] / 639 * 1000, 1), round(seen["measured"]["v"] / 479 * 1000, 1)]

    def answer(self, prompt, png):
        self.asked.append(prompt)
        name = next((n for n in sorted(self.things, key=len, reverse=True) if n in prompt), None)
        if prompt.startswith("Look at"):
            place, thing = re.match(r"Look at (.*?)\. Is (.*?) resting", prompt).groups()
            gap = np.linalg.norm((self.things[thing] - self.things[place])[:2])
            return "Yes, it is there." if gap < 0.05 and thing not in self.held.values() else "No, it is elsewhere."
        if not png.startswith(b"camera:") or name is None:
            return "null"                                        # an enlarged crop, or an unknown thing
        camera = png[7:].decode()
        if "two ends" in prompt:
            length, degrees = self.long_side.get(name, (0.0, 0.0))
            half = length / 2 * np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees)), 0.0])
            ends = [self._pixel(camera, self.things[name] + half), self._pixel(camera, self.things[name] - half)]
            return "null" if None in ends else json.dumps([{"point_2d": ends[0]}, {"point_2d": ends[1]}])
        pixel = self._pixel(camera, self.things[name])
        return "null" if pixel is None else json.dumps({"point_2d": pixel})


@pytest.fixture(scope="module")
def skills():
    public = load_skills(SEED)
    assert sorted(public) == TOOLS and sorted(router_tools(SEED)) == TOOLS
    Bench.robot_io = importlib.import_module("robot_io")
    Bench.camera_calibration = importlib.import_module("camera_calibration")
    return public


def test_seed_passes_the_library_checks_and_its_example_uses_its_own_tools(skills):
    split = load_split(ROOT / "splits/agentic-v2.yaml")
    assert check(SEED, split.train, split.test) == []
    blocks = re.findall(r"```python\n(.*?)```", (SEED / "harness/ROUTER_EXAMPLE.md").read_text(encoding="utf-8"), re.S)
    assert len(blocks) == 1
    for code in blocks:
        tree = check_program(code, skills)
        called = {f"{n.func.value.id}.{n.func.attr}" for n in ast.walk(tree) if isinstance(n, ast.Call)
                  and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name)}
        assert called and called <= set(skills)                  # the router copies names from the example


def test_pick_up_turns_the_jaws_across_the_long_side_and_lifts_past_the_asked_height(skills):
    manipulate = importlib.import_module("manipulate")
    for degrees, yaw in ((90.0, 0.0), (0.0, -90.0), (45.0, -45.0)):   # long side along y, along x, diagonal
        bench = Bench({"the spoon": [0.2, 0.05, 0.80]}, {"the spoon": (0.16, degrees)})
        picked = skills["manipulate.pick_up"](bench, "the spoon")
        assert picked["ok"], picked["why"]
        assert picked["measured"]["yaw_deg"] == pytest.approx(yaw, abs=2.0)
        assert picked["measured"]["arm"] == "right" and bench.held["right"] == "the spoon"
        assert picked["measured"]["lifted_m"] >= 0.10 and bench.things["the spoon"][2] >= 0.90
        # at yaw 0 the jaws close along world x: the wrist's y axis lies along x
        w, x, y, z = bench.pose("right")[1]
        jaw = np.array([2*(x*y - w*z), 1 - 2*(x*x + z*z), 2*(y*z + w*x)])
        along = np.array([math.cos(math.radians(degrees)), math.sin(math.radians(degrees)), 0.0])
        assert abs(jaw @ along) < 0.05                           # jaws at a right angle to the long side
    ball = Bench({"the ball": [-0.2, 0.05, 0.80]})
    rolled = skills["manipulate.pick_up"](ball, "the ball")
    assert rolled["ok"] and rolled["measured"]["arm"] == "left" and rolled["measured"]["yaw_deg"] == 0.0
    assert manipulate._closing_yaw(ball, "the ball", 0.80) is None       # no long side: any direction


def test_pick_up_reports_a_miss_without_pretending_and_refuses_a_second_object(skills):
    bench = Bench({"the coin": [0.2, 0.05, 0.80]})
    bench.set_gripper = lambda arm, closed: (bench.gap.__setitem__(arm, 1.0 if not closed else 0.0)
                                             or {"ok": True, "measured": {"opening": bench.gap[arm]}, "why": ""})
    missed = skills["manipulate.pick_up"](bench, "the coin")
    assert not missed["ok"] and "closed on nothing" in missed["why"] and bench.gap["right"] == 1.0
    assert skills["manipulate.pick_up"](bench, "the hat")["why"].startswith("the vision model did not find")
    assert not skills["manipulate.pick_up"](bench, "the coin", lift_m=0)["ok"]
    full = Bench({"the coin": [0.2, 0.05, 0.80], "the key": [0.25, 0.1, 0.80]})
    assert skills["manipulate.pick_up"](full, "the coin")["ok"]
    again = skills["manipulate.pick_up"](full, "the key")
    assert not again["ok"] and "already holds" in again["why"]


def test_held_thing_is_carried_up_across_and_released_at_the_right_height(skills):
    for tool, name, above in (("manipulate.place_on", "the plate", 0.03), ("manipulate.put_in", "the bin", 0.10)):
        bench = Bench({"the cup": [0.2, 0.05, 0.80], name: [0.1, 0.2, 0.82]})
        nothing = skills[tool](bench, name)
        assert not nothing["ok"] and "pick the thing up first" in nothing["why"]
        assert skills["manipulate.pick_up"](bench, "the cup")["ok"]
        low = min(bench.things["the cup"][2] for _ in [0])
        placed = skills[tool](bench, name)
        assert placed["ok"] and placed["measured"]["release_height_m"] == pytest.approx(above, abs=0.005)
        assert bench.held["right"] is None and bench.gap["right"] == 1.0
        assert bench.things["the cup"][:2] == pytest.approx([0.1, 0.2], abs=0.005)
        assert bench._grasp_point("right")[2] >= 0.82 + 0.14 and low >= 0.90     # travelled high, ended back up
        assert skills["check.placed"](bench, "the cup", name)["measured"]["placed"] is True
        assert skills["check.placed"](bench, name, "the cup")["ok"]


def test_home_clears_the_view_and_holding_reads_the_jaws(skills):
    bench = Bench({"the cup": [0.2, 0.05, 0.80]})
    assert skills["check.holding"](bench, "right")["measured"] == {"holding": False, "opening": 1.0}
    assert skills["manipulate.pick_up"](bench, "the cup")["ok"]
    assert skills["check.holding"](bench, "right")["measured"]["holding"] is True
    assert skills["manipulate.home"](bench, "right")["ok"]
    assert bench.pose("right")[0] == pytest.approx([0.3005, -0.3523, 0.9215], abs=1e-3)
    assert bench.held["right"] == "the cup"                      # going home does not drop what it holds
    assert not skills["manipulate.home"](bench, "both")["ok"] and not skills["check.holding"](bench, "up")["ok"]
