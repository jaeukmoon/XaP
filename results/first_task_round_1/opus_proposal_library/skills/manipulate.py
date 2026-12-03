"""Grasp-and-lift built from measured state: the router names the object, the skill does the wiring."""
import numpy as np

import measure
import robot_io

# Pointing-down approaches 0.10 m above located objects were reachable in every practice layout.
HOVER_M = 0.10
# Pointing-down approaches stalled 0.008 to 0.015 m short of the target; that is close enough to grasp from.
NEAR_M = 0.015


def _go(robot, arm, point, closed=None):
    """Drive the grasp point between the fingers to `point` with the gripper pointing down."""
    wxyz = robot_io.POINTING["down"]
    wrist = np.asarray(point, float) - robot_io.GRASP_AHEAD_M * robot_io._forward(wxyz)
    return robot.move_eef(arm, wrist.tolist(), quaternion_wxyz=wxyz, gripper_closed=closed, tolerance_m=NEAR_M)


def _grasp_z(robot, arm):
    return robot_io.arm_state(robot, arm)["measured"]["position"][2]


def pick_up(robot, target, lift_m=0.10):
    """Grasp a described object from above with the nearest arm and lift it lift_m metres; does every step itself. measured: arm, object_point, opening, lifted_m, attempts."""
    if isinstance(lift_m, bool) or not isinstance(lift_m, (int, float)) or not lift_m > 0:
        return {"ok": False, "measured": {}, "why": "lift_m is the lift height in metres, above 0, e.g. 0.10 for 10 cm"}
    measured, why = {"attempts": 0}, ""
    for attempt in (1, 2):
        measured["attempts"] = attempt
        found = measure.locate(robot, target)
        if not found["ok"]:
            return {"ok": False, "measured": measured, "why": found["why"]}
        x, y, z = found["measured"]["point"]
        arm = found["measured"]["nearest_arm"]
        measured.update(arm=arm, object_point=[x, y, z])
        above = _go(robot, arm, [x, y, z + HOVER_M], closed=False)
        if not above["ok"]:
            return {"ok": False, "measured": measured,
                    "why": f"the {arm} arm cannot reach above {target}: {above['why']}"}
        if robot.opening(arm) < 0.5:
            robot.set_gripper(arm, False)
        # Down to the located point; stopping early on contact with the object or table is expected.
        _go(robot, arm, [x, y, z])
        start_z = _grasp_z(robot, arm)
        closed = robot.set_gripper(arm, True)
        measured["opening"] = closed["measured"]["opening"]
        if measured["opening"] <= 0:
            why = f"the fingers closed on nothing at {target}"
            robot.set_gripper(arm, False)
            _go(robot, arm, [x, y, z + HOVER_M], closed=False)
            continue
        lifted = _go(robot, arm, [x, y, start_z + lift_m], closed=True)
        measured["lifted_m"] = round(_grasp_z(robot, arm) - start_z, 4)
        measured["opening"] = round(robot.opening(arm), 3)
        if measured["opening"] <= 0:
            return {"ok": False, "measured": measured, "why": f"{target} slipped out while lifting"}
        if not lifted["ok"]:
            return {"ok": False, "measured": measured, "why": f"holding {target} but the lift stopped: {lifted['why']}"}
        return {"ok": True, "measured": measured, "why": f"holding {target} {measured['lifted_m']} m above where it was grasped"}
    return {"ok": False, "measured": measured, "why": why + " twice; describe the object differently"}
