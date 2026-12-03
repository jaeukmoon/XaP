"""The zero-task seed's camera and pointing skills: geometry must agree with itself, and bad input is refused."""
import json
from pathlib import Path

import numpy as np
import pytest

from rsl.library import check
from rsl.native.program import load_skills
from rsl.splits import load_split

ROOT = Path(__file__).resolve().parents[1]
SEED = ROOT / "seeds/task-naive"


class Rig:
    """Two arms with settable poses, three blank 640x480 frames and a scripted vision model."""

    def __init__(self, replies=()):
        self.poses = {"left": ([-0.2, 0.0, 0.95], [1.0, 0, 0, 0]), "right": ([0.2, 0.0, 0.95], [1.0, 0, 0, 0])}
        self.replies, self.asked = list(replies), []
        self.vlm = self.answer if replies else None

    def pose(self, arm):
        position, wxyz = self.poses[arm]
        return np.asarray(position, float), np.asarray(wxyz, float)

    def images(self):
        return {name: np.zeros((480, 640, 3), np.uint8) for name in ("cam_high", "cam_left_wrist", "cam_right_wrist")}

    def opening(self, arm):
        return 1.0

    def png(self, camera="cam_high"):
        return b"whole frame"

    def answer(self, prompt, png):
        self.asked.append(png)
        return self.replies.pop(0)


HIDDEN = {"camera_calibration": ("pixel_ray", "world_to_pixel", "triangulate", "wrist_view_pose"), "robot_io": ("point_at",)}


@pytest.fixture(scope="module")
def skills():
    """The router's tools plus the building blocks that only other skills may call."""
    import importlib

    public = load_skills(SEED)
    assert sorted(public) == ["measure.locate", "robot_io.arm_state", "robot_io.inspect_view", "robot_io.move_arm",
                              "robot_io.set_gripper"]
    blocks = {f"{module}.{name}": getattr(importlib.import_module(module), "_" + name)
              for module, names in HIDDEN.items() for name in names}
    return {**public, **blocks}


def test_seed_passes_the_library_checks():
    split = load_split(ROOT / "splits/agentic-v2.yaml")
    assert check(SEED, split.train, split.test) == []


def test_projection_inverts_the_pixel_ray(skills):
    rig = Rig()
    for camera, pixel in (("cam_high", (412.0, 233.0)), ("cam_high", (20.0, 470.0)), ("cam_left_wrist", (300.0, 200.0))):
        ray = skills["camera_calibration.pixel_ray"](rig, camera, *pixel, plane_z=0.765)
        back = skills["camera_calibration.world_to_pixel"](rig, camera, *ray["measured"]["point_on_plane"])
        assert back["ok"] and back["measured"]["in_view"]
        assert (back["measured"]["u"], back["measured"]["v"]) == pytest.approx(pixel, abs=0.1)
    behind = skills["camera_calibration.world_to_pixel"](rig, "cam_high", 0.0, -1.0, 2.0)
    assert not behind["ok"] and "behind" in behind["why"]
    outside = skills["camera_calibration.world_to_pixel"](rig, "cam_high", 3.0, 0.5, 0.765)
    assert outside["ok"] and not outside["measured"]["in_view"]
    assert not skills["camera_calibration.world_to_pixel"](rig, "cam_top", 0.0, 0.0, 0.8)["ok"]


def test_wrist_view_pose_centres_the_target_and_two_views_recover_it(skills):
    rig, target = Rig(), [0.12, 0.08, 0.80]
    view = skills["camera_calibration.wrist_view_pose"](rig, "right", *target, distance=0.25)
    assert view["ok"] and view["measured"]["camera_position"][2] > target[2] + 0.2
    assert np.linalg.norm(view["measured"]["wxyz"]) == pytest.approx(1.0, abs=1e-3)
    rig.poses["right"] = (view["measured"]["position"], view["measured"]["wxyz"])
    wrist = skills["camera_calibration.world_to_pixel"](rig, "cam_right_wrist", *target)["measured"]
    assert (wrist["u"], wrist["v"]) == pytest.approx((320, 240), abs=1.0) and wrist["distance_m"] == pytest.approx(0.25, abs=1e-3)
    head = skills["camera_calibration.world_to_pixel"](rig, "cam_high", *target)["measured"]
    found = skills["camera_calibration.triangulate"](rig, "cam_high", head["u"], head["v"],
                                                     "cam_right_wrist", wrist["u"], wrist["v"])
    assert found["ok"] and found["measured"]["point"] == pytest.approx(target, abs=0.002)
    assert found["measured"]["ray_gap_m"] < 0.002
    other = skills["camera_calibration.triangulate"](rig, "cam_high", head["u"] + 150, head["v"],
                                                     "cam_right_wrist", wrist["u"], wrist["v"])
    assert not other["ok"] and "pixels" in other["why"]
    assert not skills["camera_calibration.triangulate"](rig, "cam_high", 1, 1, "cam_high", 2, 2)["ok"]
    assert not skills["camera_calibration.wrist_view_pose"](rig, "right", *target, distance=2.0)["ok"]


def test_point_at_scales_the_model_answer_and_refines_on_an_enlarged_crop(skills):
    point = skills["robot_io.point_at"]
    rig = Rig(['Here: {"point_2d": [500, 250]}', '{"point_2d": [250, 750]}'])
    result = point(rig, "cam_high", "the red cube")
    assert result["ok"] and result["measured"]["refined"]
    assert (result["measured"]["coarse_u"], result["measured"]["coarse_v"]) == (319.5, 119.8)
    # the crop is a third of the frame around the coarse point: columns 212..424, rows 39..198
    assert (result["measured"]["u"], result["measured"]["v"]) == pytest.approx((212 + 0.25 * 212, 39 + 0.75 * 159), abs=0.1)
    assert rig.asked[0] == b"whole frame" and rig.asked[1][:8] == b"\x89PNG\r\n\x1a\n"
    assert int.from_bytes(rig.asked[1][16:20], "big") == 639 and int.from_bytes(rig.asked[1][20:24], "big") == 480
    coarse_only = point(Rig(['{"point_2d": [0, 1000]}', "I cannot tell."]), "cam_high", "the cup")
    assert coarse_only["ok"] and coarse_only["measured"] == {"u": 0.0, "v": 479.0, "refined": False}
    missing = point(Rig(["null"]), "cam_high", "a banana")
    assert not missing["ok"] and "did not find a banana" in missing["why"]
    assert not point(Rig(), "cam_high", "the cup")["ok"]            # no vision model
    assert not point(Rig(["{}"]), "cam_side", "the cup")["ok"]      # no such camera
    assert json.dumps(result)                                       # plain values only


class Scene(Rig):
    """A rig whose vision model points at one hidden thing through the same camera model."""

    def __init__(self, skills, truth, reachable=True, wrists_see_at_start=False):
        super().__init__()
        self.skills, self.truth, self.reachable, self.moves = skills, truth, reachable, []
        self.wrists_see_at_start = wrists_see_at_start
        self.poses = {"left": ([-0.3, -0.352, 0.9215], [0.707, 0, 0, 0.7072]),   # the simulator's start poses
                      "right": ([0.3, -0.352, 0.9215], [0.707, 0, 0, 0.7072])}
        self.vlm = self.answer

    def png(self, camera="cam_high"):
        return b"camera:" + camera.encode()

    def answer(self, prompt, png):
        if not png.startswith(b"camera:"):
            return "null"  # the enlarged crop: keep the first answer
        if "wrist" in png.decode() and not self.moves and not self.wrists_see_at_start:
            return "null"
        seen = self.skills["camera_calibration.world_to_pixel"](self, png[7:].decode(), *self.truth)
        if not (seen["ok"] and seen["measured"]["in_view"]):
            return "null"
        return json.dumps({"point_2d": [seen["measured"]["u"] / 639 * 1000, seen["measured"]["v"] / 479 * 1000]})

    def move_eef(self, arm, position, quaternion_wxyz=None):
        self.moves.append(arm)
        if not self.reachable and len(self.moves) < 4:
            return {"ok": False, "measured": {}, "why": "unreachable"}
        self.poses[arm] = (list(position), list(quaternion_wxyz))
        return {"ok": True, "measured": {}, "why": "reached"}


def test_locate_measures_a_thing_from_two_views_and_moves_an_arm_only_when_needed(skills):
    truth = [0.21, 0.07, 0.80]
    scene = Scene(skills, truth)
    found = skills["measure.locate"](scene, "the cup")    # no wrist camera sees it yet: the right arm looks
    assert found["ok"] and found["measured"]["arm_moved"] == "right" and scene.moves == ["right"]
    assert found["measured"]["nearest_arm"] == "right"
    assert found["measured"]["point"] == pytest.approx(truth, abs=0.003) and found["measured"]["ray_gap_m"] < 0.003
    again = skills["measure.locate"](scene, "the cup")    # now the wrist camera sees it as it is: no motion
    assert again["ok"] and again["measured"]["arm_moved"] is None and scene.moves == ["right"]
    assert again["measured"]["point"] == pytest.approx(truth, abs=0.003)
    left = skills["measure.locate"](Scene(skills, [-0.18, 0.02, 0.83]), "the cup")
    assert left["ok"] and left["measured"]["arm_moved"] == "left" and left["measured"]["nearest_arm"] == "left"
    assert left["measured"]["point"] == pytest.approx([-0.18, 0.02, 0.83], abs=0.003)
    still = Scene(skills, [0.25, 0.05, 0.80], wrists_see_at_start=True)
    free = skills["measure.locate"](still, "the cup")     # a wrist camera already sees it: nothing moves
    assert free["ok"] and free["measured"]["arm_moved"] is None and still.moves == []
    assert free["measured"]["point"] == pytest.approx([0.25, 0.05, 0.80], abs=0.004)
    unseen = skills["measure.locate"](Scene(skills, [0.0, -2.0, 0.8]), "the cup")
    assert not unseen["ok"] and "did not find" in unseen["why"]
    stuck = Scene(skills, truth, reachable=False)
    blocked = skills["measure.locate"](stuck, "the cup")
    assert not blocked["ok"] and "could not reach a view" in blocked["why"] and stuck.moves == ["right"] * 2
    assert blocked["measured"]["arm_moved"] is None


def test_arm_tools_read_and_move_the_grasp_point_between_the_fingers(skills):
    scene = Scene(skills, [0.0, 0.0, 0.8])
    start = skills["robot_io.arm_state"](scene, "right")["measured"]
    assert start["position"] == pytest.approx([0.3, -0.352 + 0.15, 0.9215], abs=1e-3)    # 0.15 m ahead of the wrist
    assert start["pointing"] == pytest.approx([0, 1, 0], abs=1e-3)
    assert skills["robot_io.move_arm"](scene, "right", 0.2, 0.0, 0.85, pointing="down")["ok"]
    assert scene.pose("right")[0] == pytest.approx([0.2, 0.0, 1.0], abs=1e-3)            # the wrist is above the point
    down = skills["robot_io.arm_state"](scene, "right")["measured"]
    assert down["position"] == pytest.approx([0.2, 0.0, 0.85], abs=1e-3) and down["pointing"] == pytest.approx([0, 0, -1], abs=1e-3)
    assert skills["robot_io.move_arm"](scene, "right", 0.2, 0.0, 0.95)["ok"]              # keeps pointing down
    assert scene.pose("right")[0] == pytest.approx([0.2, 0.0, 1.1], abs=1e-3)
    assert not skills["robot_io.move_arm"](scene, "right", 0.2, 0.0, 0.9, pointing="up")["ok"]
    assert not skills["robot_io.move_arm"](scene, "middle", 0.2, 0.0, 0.9)["ok"]
