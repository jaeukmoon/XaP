"""Pick up described objects using calibrated RGB and measured arm state."""
import json
import re

import numpy as np

import camera_calibration
import measure
import robot_io


# The practice traces show a useful view at 0.10 m and a blocked descent within 0.02 m.
# Use the existing two-view gap limit to change the hover height if the first view fails.
HOVER_CLEARANCE_M = 0.10
HOVER_ADJUSTMENT_M = 0.03
CONTACT_CLEARANCE_M = 0.02
MOVE_TOLERANCE_M = 0.005  # Public move_eef position tolerance.
GRIPPER_STEPS = 15  # Measured close duration in the practice traces.


def _move_down(robot, arm, point, closed, yaw=0.0):
    wxyz = robot_io.POINTING["down"]
    if yaw:
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        w, x, y, z = wxyz
        wxyz = [float(value) for value in (c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w)]
    wrist = np.asarray(point) - robot_io.GRASP_AHEAD_M * robot_io._forward(wxyz)
    return robot.move_eef(arm, wrist.tolist(), quaternion_wxyz=wxyz, gripper_closed=closed)


def _cross_body_yaw(robot, wrist, target, height):
    """Estimate a cross-body pinch direction from a raised rigid body's wrist RGB axis."""
    reply = robot.vlm(
        f"Look at {target}. Only if it has an elongated, raised, solid body with two opposed "
        "side walls a gripper can pinch, mark two widely separated points at the same height "
        "along the lengthwise centerline of that body. Ignore wheels and attachments. "
        "For thin, hollow, rounded, or irregular shapes without such a body, return null. "
        'Return JSON {"axis_2d": [[x1, y1], [x2, y2]]} on a 0 to 1000 image scale '
        'or {"axis_2d": null}.',
        robot.png(wrist),
    )
    for block in re.findall(r"\{[^{}]*\}", reply):
        try:
            ends = json.loads(block)["axis_2d"]
            (x1, y1), (x2, y2) = ends
        except (KeyError, TypeError, ValueError):
            continue
        if not all(camera_calibration._finite(n) and 0 <= n <= 1000 for n in (x1, y1, x2, y2)):
            continue
        rays = [camera_calibration._pixel_ray(robot, wrist, x * 639 / 1000, y * 479 / 1000, plane_z=height)
                for x, y in ((x1, y1), (x2, y2))]
        if not all(ray["ok"] for ray in rays):
            continue
        start, end = (np.asarray(ray["measured"]["point_on_plane"][:2]) for ray in rays)
        dx, dy = end - start
        if np.hypot(dx, dy) < CONTACT_CLEARANCE_M or abs(dx) <= abs(dy):
            continue
        # Down closes along world X. Turn by the shortest yaw to pinch across the body.
        return float((np.arctan2(dy, dx) % np.pi) - np.pi / 2)
    return 0.0


def _hover_measurement(robot, wrist, target):
    head = robot_io._point_at(robot, "cam_high", target)
    near = robot_io._point_at(robot, wrist, target)
    if not head["ok"] or not near["ok"]:
        return {"ok": False, "measured": {}, "why": "; ".join(
            view["why"] for view in (head, near) if not view["ok"])}
    u, v = head["measured"]["u"], head["measured"]["v"]
    result = camera_calibration._triangulate(
        robot, "cam_high", u, v, wrist, near["measured"]["u"], near["measured"]["v"])
    result["measured"]["head_pixel"] = [u, v]
    return result


def pick_up(robot, target, lift_m=0.10):
    """Pick up a described object and lift it straight up by lift_m metres; pass the object description from the instruction."""
    if not isinstance(target, str) or not target.strip() or not camera_calibration._finite(lift_m) or lift_m <= 0:
        return {"ok": False, "measured": {}, "why": "describe the object and give a positive lift distance in metres"}
    if robot.remaining_steps <= GRIPPER_STEPS:
        return {"ok": False, "measured": {}, "why": "too few steps for pickup; use a fresh episode"}
    views = robot.images()
    if robot.vlm is None or not all(camera in views for camera in camera_calibration.CAMERAS):
        return {"ok": False, "measured": {}, "why": "enable vision with head and both wrist RGB views for arm selection"}

    initial = measure.locate(robot, target.strip())
    if not initial["ok"]:
        return initial
    coarse = np.asarray(initial["measured"]["point"])
    arm = initial["measured"]["nearest_arm"]
    wrist = f"cam_{arm}_wrist"
    measured = {"arm": arm, "initial_point": coarse.tolist()}

    def finish(ok, why):
        return {"ok": ok, "measured": measured, "why": why}

    grasp_yaw = 0.0
    landmark = f"a solid grasp point near the center of {target}, avoiding holes and thin edges"
    # A move can miss its goal and still leave a useful calibrated wrist view.
    for clearance, visual_target in ((HOVER_CLEARANCE_M, landmark),
                                     (HOVER_CLEARANCE_M - HOVER_ADJUSTMENT_M, target),
                                     (None, landmark)):
        if robot.remaining_steps <= GRIPPER_STEPS:
            return finish(False, "too few steps after localisation; use a fresh episode")
        if clearance is not None:
            hover = _move_down(robot, arm, coarse + [0, 0, clearance], closed=False)
            if not hover["ok"]:
                reason = hover["why"]
                continue
        if robot.opening(arm) < 0.5:
            opened = robot.set_gripper(arm, False)
            if not opened["ok"] or robot.opening(arm) < 0.5:
                return finish(False, "the gripper did not open at hover; clear it before trying again")
        fresh = _hover_measurement(robot, wrist, visual_target)
        if not fresh["ok"]:
            reason = fresh["why"]
            continue
        point = np.asarray(fresh["measured"]["point"])
        tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
        if np.linalg.norm(point - coarse) > HOVER_CLEARANCE_M or point[2] >= tip[2]:
            reason = "the new point is too far from the initial estimate or is above the gripper"
            continue
        measured.update(hover_point=point.tolist(), ray_gap_m=fresh["measured"]["ray_gap_m"])
        if clearance is not None:
            align_point = [*point[:2], tip[2]]
            if tip[2] - point[2] >= HOVER_ADJUSTMENT_M:
                grasp_yaw = _cross_body_yaw(robot, wrist, target, float(point[2]))
            aligned = _move_down(robot, arm, align_point, closed=False, yaw=grasp_yaw)
            if grasp_yaw and not aligned["ok"]:
                grasp_yaw = 0.0
                aligned = _move_down(robot, arm, align_point, closed=False)
            if not aligned["ok"]:
                reason = aligned["why"]
                continue
            if grasp_yaw:
                measured["grasp_yaw_deg"] = round(float(np.rad2deg(grasp_yaw)), 1)
        # From a partially reached hover, align during the open-gripper descent.
        break
    else:
        return finish(False, f"no reliable observation at hover: {reason}. Check that the target is visible and reachable before retrying.")

    if robot.remaining_steps <= GRIPPER_STEPS:
        return finish(False, "too few steps to descend and lift; use a fresh episode")
    descent = _move_down(robot, arm, point, closed=False, yaw=grasp_yaw)
    tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
    offset = tip - point
    measured["contact_point"] = tip.tolist()
    if not descent["ok"] and not (
        np.linalg.norm(offset[:2]) <= 2 * MOVE_TOLERANCE_M
        and 0 <= offset[2] <= CONTACT_CLEARANCE_M
    ):
        return finish(False, f"descent stopped outside grasp range: {descent['why']}")
    if robot.remaining_steps <= GRIPPER_STEPS:
        return finish(False, "too few steps to close and lift; use a fresh episode")

    grip = robot.set_gripper(arm, True)
    measured["opening"] = robot.opening(arm)
    if not grip["ok"] or measured["opening"] <= 0:
        return finish(False, "the gripper closed empty or could not close; try a clearer view of the graspable part")
    tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
    lift = _move_down(robot, arm, tip + [0, 0, lift_m + MOVE_TOLERANCE_M], closed=True, yaw=grasp_yaw)
    raised = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"]) - tip
    measured.update(gripper_rise_m=round(float(raised[2]), 4), opening=robot.opening(arm))
    if not lift["ok"]:
        return finish(False, f"the vertical lift was blocked: {lift['why']}")
    if measured["opening"] <= 0:
        return finish(False, "the gripper lost the object during the lift; reobserve it before retrying")

    after = robot_io._point_at(robot, "cam_high", visual_target)
    if not after["ok"]:
        return finish(False, "lift motion completed but the head view could not confirm the target moved; inspect before retrying")
    before_pixel = np.asarray(fresh["measured"]["head_pixel"])
    after_pixel = np.array([after["measured"]["u"], after["measured"]["v"]])
    start = camera_calibration._world_to_pixel(robot, "cam_high", *point)
    end = camera_calibration._world_to_pixel(robot, "cam_high", *(point + raised))
    if start["ok"] and end["ok"]:
        shift = np.array([end["measured"][axis] - start["measured"][axis] for axis in ("u", "v")])
        observed = after_pixel - before_pixel
        if np.linalg.norm(observed - shift) < np.linalg.norm(shift) / 2:
            return finish(True, "the gripper lifted while holding and the target followed in the head view")
    return finish(False, "lift motion completed but the head view did not confirm target movement; inspect before retrying")
