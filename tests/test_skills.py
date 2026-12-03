from pathlib import Path
import shutil

import numpy as np
import pytest

from rsl.native.program import load_skills
from rsl.native.robot import Robot
from test_native import FakeRPC

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def skills(tmp_path):
    workspace = Path(shutil.copytree(ROOT / "library", tmp_path / "ws"))
    return load_skills(workspace)


def camera_module():
    import importlib
    import sys
    sys.path.insert(0, str(ROOT / "library" / "skills"))
    return importlib.import_module("camera")


def test_unknown_geometry_rejects_unresolved_gripper_motion():
    assert camera_module().estimate_xy([[4, 4], [4, 4], [4, 4]], np.zeros((3, 3)), [6, 9]) is None


class HoldingRPC(FakeRPC):
    """Closing near (0.24, -0.23) on the table leaves the fingers 0.3 open (an object is held)."""

    holding = False

    def request(self, op, **kwargs):
        reply = super().request(op, **kwargs)
        if op == "chunk_step":
            closing = self.target["right"]["gripper_opening"] == 0.0
            near = np.linalg.norm(self.pos[1, :2] - [0.24, -0.23]) < 0.02 and self.pos[1, 2] < 0.765 + 0.2
            self.holding = closing and (self.holding or near)
            if self.holding:
                self.opening[1] = 0.3
        return reply


def test_pick_up_reports_empty_and_held_grasps(skills):
    empty = skills["grasp.pick_up"](Robot(FakeRPC(step_limit=500), "e"), 0.1, -0.1)
    assert not empty["ok"] and "closed on nothing" in empty["why"]
    rpc = HoldingRPC(step_limit=500)
    rpc.pos[1] = [0.24, -0.23, 0.95]
    held = skills["grasp.pick_up"](Robot(rpc, "e"), 0.24, -0.23)
    assert held["ok"] and held["measured"]["arm"] == "right" and held["measured"]["opening"] == 0.3
    assert not skills["grasp.pick_up"](Robot(FakeRPC(), "e"), 0.9, 0.0)["ok"]          # outside the table


def test_locate_object_uses_the_vlm_point(skills):
    import json

    class ColorRPC(FakeRPC):
        def request(self, op, **kwargs):
            reply = super().request(op, **kwargs)
            if op == "teacher_observation":
                reply["cam_high"] = np.zeros((101, 101, 4), np.uint8)
                reply.update(depth="forbidden", intrinsics="forbidden", camera_pose="forbidden")
            return reply

    rpc = ColorRPC()
    def visual_point(prompt, png):
        xy = rpc.pos[1, :2] if "fingertips" in prompt else [0.24, -0.23]
        return json.dumps({"point_2d": [500 + 1000*xy[0], 500 + 1000*xy[1]]})

    robot = Robot(rpc, "e", vlm=visual_point)
    found = skills["perception.locate_object"](robot, "purple cube")
    assert found["ok"] and found["measured"] == {"pixel": [74, 27], "x": 0.24, "y": -0.23}
    assert robot.images()["cam_high"].shape == (101, 101, 3)
    assert not {"depth", "intrinsics", "camera_pose"}.intersection(robot.obs)
    blind = Robot(FakeRPC(), "e", vlm=lambda prompt, png: "I cannot see it")
    assert not skills["perception.locate_object"](blind, "purple cube")["ok"]
    assert not skills["perception.locate_object"](Robot(FakeRPC(), "e"), "purple cube")["ok"]
