"""Locate an object using RGB and measured end-effector motion."""
import json
import re

import camera
import numpy as np


def _pixel(robot, target):
    reply = robot.vlm(
        f"Point at {target}. Return JSON with point_2d as [x, y] on a 0 to 1000 scale. "
        "Return null if the target is occluded.", robot.png("cam_high"))
    for block in re.findall(r"\{[^{}]*\}", reply):
        try:
            xy = np.asarray(json.loads(block)["point_2d"], dtype=float)
        except (KeyError, TypeError, ValueError):
            continue
        if xy.shape == (2,) and np.all((0 <= xy) & (xy <= 1000)):
            h, w = robot.images()["cam_high"].shape[:2]
            return xy * np.array([w - 1, h - 1]) / 1000
    return None


def locate_object(robot, name, arm="right"):
    """Estimate target x,y by observing three poses of an open gripper in the head RGB image."""
    if robot.vlm is None or arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "select a valid arm and enable RGB vision"}
    target = _pixel(robot, name)
    if target is None:
        return {"ok": False, "measured": {}, "why": "target not identifiable; inspect the head view"}
    if robot.opening(arm) < 0.5:
        return {"ok": False, "measured": {}, "why": "use a free open arm for visual localization"}
    origin, _ = robot.pose(arm)
    positions, pixels = [], []
    # A horizontal probe keeps gripper orientation and height fixed.
    dx = 0.06 if origin[0] <= 0 else -0.06
    dy = 0.06 if origin[1] <= 0 else -0.06
    for offset in (None, [dx, 0, 0], [0, dy, 0]):
        if offset is not None:
            step = robot.move_eef(arm, origin + offset, max_steps=20)
            if not step["ok"]:
                return step
        tip = _pixel(robot, f"the midpoint between the two fingertips of the robot's {arm} gripper")
        if tip is None:
            return {"ok": False, "measured": {}, "why": "gripper not visible; reposition the free arm"}
        pixels.append(tip)
        positions.append(robot.pose(arm)[0])
    xy = camera.estimate_xy(pixels, positions, target)
    if xy is None:
        return {"ok": False, "measured": {}, "why": "gripper motion was not resolved in RGB; change viewpoint or arm"}
    return {"ok": True, "measured": {"x": round(float(xy[0]), 3), "y": round(float(xy[1]), 3),
                                     "pixel": target.round().astype(int).tolist()},
            "why": "approximate planar position from observed gripper motion; verify alignment before closing"}
