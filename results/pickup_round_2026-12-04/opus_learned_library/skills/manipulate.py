"""Sub-goals the router can name: pick a thing up, put the held thing somewhere, clear the view.

Camera-only rewrites of pre-provided skills from open-robot-skills (GaP, Apache-2.0) and the general
RoboDojo tools of PyRUA-Lean (Apache-2.0). The step order and the checks are theirs; the sensing is this
library's: vision-model pointing, two-view measurement and measured arm state. No depth, masks or
planner. docs/outside_skills_port.md lists which source skill became which function.
"""
import math

import numpy as np

import camera_calibration
import measure
import robot_io

HOVER_M = 0.10        # go to this height above a located point first, then straight down (GaP approach_above)
LOW_HOVER_M = 0.05    # second, lower hover: a far point missed by 0.040 m at the high hover
HOVER_TOL_M = 0.03    # hover misses of 0.013 m and 0.040 m stopped whole picks; the hover is only an approach
GRIP_DEPTH_M = 0.03   # pads go this far below the located (top) point before closing
PULL_M = 0.10        # a lift that falls short moves the held thing this far toward the arm's start
REFINE_MAX_M = 0.06  # a wrist re-aim farther than this from the two-view point is not trusted
CARRY_M = 0.15        # a held thing rises this far above where it goes before it travels (GaP lift first)
RELEASE_ON_M = 0.03   # open this far above a surface (GaP place_release)
RELEASE_IN_M = 0.10   # open this far above a container's rim (GaP transport_descend_linear)
NEAR_M = 0.02         # a descent may stop on the object or the table
AIM_M = 0.03          # closing farther than this from the located point grabs nothing (GaP verify_reach)
EMPTY_OPENING = 0.01  # jaws at their mechanical stop hold nothing (GaP verify_grip); measured 0.0 when empty
OPEN_OPENING = 0.9   # an open gripper reads 1.0; a closed one holding a wide bottle read 0.6
ROUND_M = 0.04        # ends closer than this: the thing has no long side, any jaw direction will do
# Wrist positions read from the arm state at the start of an episode, where no arm hides the table.
HOME = {"left": [-0.2995, -0.3523, 0.9215], "right": [0.3005, -0.3523, 0.9215]}


def _down(yaw_deg=0.0):
    """Wrist quaternion (w, x, y, z) for a gripper pointing down, turned yaw_deg about the vertical."""
    half = math.radians(yaw_deg) / 2
    cw, cz = math.cos(half), math.sin(half)
    w, x, y, z = robot_io.POINTING["down"]
    return [cw*w - cz*z, cw*x - cz*y, cw*y + cz*x, cw*z + cz*w]


def _go(robot, arm, point, wxyz, closed=None, tolerance_m=0.005):
    """Drive the grasp point between the fingers to `point`."""
    wrist = np.asarray(point, float) - robot_io.GRASP_AHEAD_M * robot_io._forward(wxyz)
    return robot.move_eef(arm, wrist.tolist(), quaternion_wxyz=wxyz, gripper_closed=closed, tolerance_m=tolerance_m)


def _grasp_point(robot, arm):
    return np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])


def _holding_arm(robot):
    held = [arm for arm in ("left", "right") if EMPTY_OPENING < robot.opening(arm) < OPEN_OPENING]
    return held[0] if len(held) == 1 else None


def _closing_yaw(robot, target, plane_z):
    """Yaw that closes down-pointing jaws across a thing's narrow side, or None when it has no long side.

    GaP proposing-short-axis-grasps takes the long axis from an oriented box; here it comes from the two
    ends the vision model points at in the head picture, put on the horizontal plane at the thing's height.
    """
    ends = robot_io._ends(robot, "cam_high", target)
    if ends is None:
        return None
    points = [camera_calibration._pixel_ray(robot, "cam_high", u, v, plane_z=plane_z) for u, v in ends]
    if not all(p["ok"] for p in points):
        return None
    (ax, ay, _), (bx, by, _) = (p["measured"]["point_on_plane"] for p in points)
    if math.hypot(bx - ax, by - ay) < ROUND_M:
        return None
    # At yaw 0 the jaws close along world x. They must close at a right angle to the long side.
    yaw = math.degrees(math.atan2(by - ay, bx - ax)) + 90.0
    return (yaw + 90.0) % 180.0 - 90.0


def _home(robot, arm):
    """Back to the start pose, open: the wrist camera sees the table again for the next locate."""
    robot.move_eef(arm, HOME[arm], quaternion_wxyz=robot_io.POINTING["forward"], gripper_closed=False, tolerance_m=0.03)


def _refined(robot, arm, target, x, y, z):
    """x, y re-read from this arm's wrist camera while it hovers close above the thing, on the plane at height z.

    Two locates of one toy car in one episode differed by 0.027 m, about the car's width; the close wrist
    view costs no control steps. Keeps x, y when the wrist camera does not see the thing or disagrees a lot.
    """
    camera = f"cam_{arm}_wrist"
    seen = robot_io._point_at(robot, camera, target)
    if not seen["ok"]:
        return x, y, None
    ray = camera_calibration._pixel_ray(robot, camera, seen["measured"]["u"], seen["measured"]["v"], plane_z=z)
    if not ray["ok"]:
        return x, y, None
    nx, ny, _ = ray["measured"]["point_on_plane"]
    shift = math.hypot(nx - x, ny - y)
    if shift > REFINE_MAX_M:
        return x, y, round(shift, 3)
    return nx, ny, round(shift, 3)


def _grasp_once(robot, arm, target, x, y, z, yaw):
    """Hover, re-aim from the wrist view, open, descend below the located top, close. Returns a small record; held True when the jaws stopped on something."""
    wxyz = _down(yaw)
    record = {"yaw_deg": round(yaw, 1), "held": False}
    # The hover is only an approach: a pose a few cm off is fine; a lower hover reaches farther.
    for hover in (HOVER_M, LOW_HOVER_M):
        above = _go(robot, arm, [x, y, z + hover], wxyz, closed=False, tolerance_m=HOVER_TOL_M)
        if above["ok"]:
            break
    else:
        record["unreachable"] = above["why"]
        return record
    x, y, record["wrist_shift_m"] = _refined(robot, arm, target, x, y, z)
    if record["wrist_shift_m"] and record["wrist_shift_m"] <= REFINE_MAX_M:
        _go(robot, arm, [x, y, z + hover], wxyz, closed=False, tolerance_m=HOVER_TOL_M)
    record["aim"] = [round(x, 4), round(y, 4)]
    if robot.opening(arm) < OPEN_OPENING:
        robot.set_gripper(arm, False)
    # The located point is the thing's visible top: pads closing there catch only its upper edge.
    _go(robot, arm, [x, y, z - GRIP_DEPTH_M], wxyz, tolerance_m=0.05)   # stopping on the thing or the table is expected
    at = _grasp_point(robot, arm)
    record["closed_at"] = at.round(3).tolist()
    if math.hypot(at[0] - x, at[1] - y) > AIM_M:
        _go(robot, arm, [x, y, z + HOVER_M], wxyz, closed=False, tolerance_m=HOVER_TOL_M)
        return record
    record["opening"] = round(robot.set_gripper(arm, True)["measured"]["opening"], 3)
    record["held"] = record["opening"] > EMPTY_OPENING
    if not record["held"]:
        robot.set_gripper(arm, False)
        _go(robot, arm, [x, y, z + HOVER_M], wxyz, closed=False, tolerance_m=HOVER_TOL_M)
    return record


def pick_up(robot, target, lift_m=0.10, yaw_deg=None):
    """Grasp a described thing from above with the nearer arm and lift it lift_m metres; tries two jaw directions itself. measured: arm, point, yaw_deg, opening, lifted_m, tries."""
    if isinstance(lift_m, bool) or not isinstance(lift_m, (int, float)) or not 0 < lift_m <= 0.3:
        return {"ok": False, "measured": {}, "why": "lift_m is the lift height in metres, above 0 and at most 0.3"}
    if _holding_arm(robot):
        return {"ok": False, "measured": {"arm": _holding_arm(robot)},
                "why": f"the {_holding_arm(robot)} gripper already holds something; put it down first"}
    found = measure.locate(robot, target)
    if not found["ok"]:
        return found
    x, y, z = found["measured"]["point"]
    arm = found["measured"]["nearest_arm"]
    measured = {"arm": arm, "point": [x, y, z], "tries": []}
    wanted = _closing_yaw(robot, target, z) if yaw_deg is None else float(yaw_deg)
    wanted = wanted or 0.0
    # Two tries in one call: the measured jaw direction, then a quarter turn from it.
    for yaw in (wanted, (wanted + 180.0) % 180.0 - 90.0):
        tried = _grasp_once(robot, arm, target, x, y, z, yaw)
        measured["tries"].append(tried)
        if tried["held"]:
            break
    else:
        _home(robot, arm)
        last = measured["tries"][-1]
        if "unreachable" in last:
            return {"ok": False, "measured": measured, "why": f"the {arm} arm cannot reach above {target}: "
                    f"{last['unreachable']}; the arm went home"}
        return {"ok": False, "measured": measured, "why": f"the fingers closed on nothing at {target} at two jaw "
                "directions; the arm went home; call pick_up again with another description of the thing"}
    measured["yaw_deg"] = round(yaw, 1)
    measured["opening"] = tried["opening"]
    at = _grasp_point(robot, arm)
    wxyz = _down(yaw)
    start_z = float(at[2])
    # Aim 0.02 m higher than asked: a lift that stops just short of lift_m does not count. Aiming 0.05 m higher
    # shook a conch out of the jaws.
    goal_z = start_z + lift_m + 0.02
    _go(robot, arm, [float(at[0]), float(at[1]), goal_z], wxyz, closed=True)   # straight up
    measured["lifted_m"] = round(float(_grasp_point(robot, arm)[2]) - start_z, 4)
    if measured["lifted_m"] < lift_m:
        # Far from the arm a lift stopped at 0.0985 m: closer to the arm's start the same height is reachable.
        toward = np.asarray(HOME[arm][:2]) - at[:2]
        toward = at[:2] + PULL_M * toward / max(float(np.linalg.norm(toward)), 1e-6)
        _go(robot, arm, [float(toward[0]), float(toward[1]), goal_z], wxyz, closed=True)
        measured["lifted_m"] = round(float(_grasp_point(robot, arm)[2]) - start_z, 4)
    measured["opening"] = round(robot.opening(arm), 3)
    if measured["opening"] <= EMPTY_OPENING:
        _home(robot, arm)
        return {"ok": False, "measured": measured, "why": f"{target} slipped out while lifting; the arm went home; "
                "call pick_up again"}
    if measured["lifted_m"] < lift_m:
        return {"ok": False, "measured": measured, "why": f"holding {target} but it rose only {measured['lifted_m']} m"}
    return {"ok": True, "measured": measured, "why": f"holding {target}, lifted {measured['lifted_m']} m"}


def _carry_and_release(robot, destination, above_m):
    arm = _holding_arm(robot)
    if arm is None:
        return {"ok": False, "measured": {}, "why": "no gripper holds anything; pick the thing up first"}
    found = measure.locate(robot, destination)
    if not found["ok"]:
        return {"ok": False, "measured": {"arm": arm}, "why": f"still holding; {found['why']}"}
    x, y, z = found["measured"]["point"]
    measured = {"arm": arm, "point": [x, y, z]}
    wxyz = robot.pose(arm)[1].tolist()
    here = _grasp_point(robot, arm)
    travel_z = max(float(here[2]), z + CARRY_M)
    # Up first, across at that height, then down: a held thing must not sweep the table (GaP held-object motion).
    for point in ([float(here[0]), float(here[1]), travel_z], [x, y, travel_z]):
        moved = _go(robot, arm, point, wxyz, closed=True, tolerance_m=0.01)
        if not moved["ok"]:
            return {"ok": False, "measured": measured,
                    "why": f"still holding; the {arm} arm cannot carry it above {destination}: {moved['why']}"}
    _go(robot, arm, [x, y, z + above_m], wxyz, closed=True, tolerance_m=NEAR_M)
    measured["release_height_m"] = round(float(_grasp_point(robot, arm)[2]) - z, 3)
    robot.set_gripper(arm, False)
    _go(robot, arm, [x, y, travel_z], wxyz, closed=False, tolerance_m=0.01)   # release, then straight back up
    measured["opening"] = round(robot.opening(arm), 3)
    return {"ok": True, "measured": measured, "why": f"released above {destination}; check where it ended up"}


def place_on(robot, destination):
    """Carry the thing a gripper holds to a described thing or surface and set it down on top. measured: arm, point, release_height_m."""
    return _carry_and_release(robot, destination, RELEASE_ON_M)


def put_in(robot, container):
    """Carry the thing a gripper holds over a described container (bin, box, basket) and drop it in. measured: arm, point, release_height_m."""
    return _carry_and_release(robot, container, RELEASE_IN_M)


def home(robot, arm):
    """Move one arm back to where it started, out of the head camera's view of the table; it keeps what it holds. measured: position."""
    if arm not in HOME:
        return {"ok": False, "measured": {}, "why": "select left or right"}
    holding = EMPTY_OPENING < robot.opening(arm) < OPEN_OPENING
    return robot.move_eef(arm, HOME[arm], quaternion_wxyz=robot_io.POINTING["forward"],
                          gripper_closed=True if holding else None, tolerance_m=0.01)
