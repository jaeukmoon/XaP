"""Grasp skills. Top-down pose and grasp height come from a successful native RoboDojo episode
(link6 quaternion about [0.5, -0.5, 0.5, 0.5], closing at z 0.94-0.96 over blocks on the table)."""
import perception

TOP_DOWN = [0.5, -0.5, 0.5, 0.5]
CLOSE_Z = 0.945  # initial link6 closing height from measured arm poses in training
APPROACH_CLEARANCE = 0.10
EMPTY_OPENING = 0.02     # measured opening at or below this after closing means nothing is held


def pick_up(robot, x, y, arm=None, lift_m=0.15, height_adjust_m=0.0):
    """Grasp and lift at (x,y); lower height_adjust_m for thin targets (metres, -0.025 to 0.05)."""
    if not isinstance(height_adjust_m, (int, float)) or not -0.025 <= height_adjust_m <= 0.05:
        return {"ok": False, "measured": {}, "why": "set height_adjust_m between -0.025 and 0.05 metres"}
    if not (-0.55 <= x <= 0.55 and -0.30 <= y <= 0.20):
        return {"ok": False, "measured": {"x": x, "y": y}, "why": "target is outside the reachable table area"}
    arm = arm or ("right" if x >= 0 else "left")
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "arm must be 'left' or 'right'"}
    close_z = CLOSE_Z + height_adjust_m
    approach = robot.move_eef(arm, [x, y, close_z + APPROACH_CLEARANCE], TOP_DOWN, gripper_closed=False,
                              tolerance_m=0.01, tolerance_rad=0.08, max_steps=70)
    if not approach["ok"]:
        return {"ok": False, "measured": {"approach": approach["measured"]},
                "why": f"could not reach above ({x:.2f}, {y:.2f}) with the {arm} arm; try the other arm"}
    descend = robot.move_eef(arm, [x, y, close_z], TOP_DOWN, gripper_closed=False,
                             tolerance_m=0.01, tolerance_rad=0.08, max_steps=30)
    if not descend["ok"]:
        return {"ok": False, "measured": descend["measured"],
                "why": "the fingers did not reach the closing pose; re-locate or change approach arm"}
    robot.set_gripper(arm, closed=True, steps=12)
    if robot.opening(arm) <= EMPTY_OPENING:
        return {"ok": False, "measured": {"arm": arm, "opening": robot.opening(arm), "close_z": close_z},
                "why": "gripper closed on nothing; re-locate, and try height_adjust_m=-0.015 for a flat target"}
    lift = robot.move_eef(arm, [x, y, close_z + lift_m], TOP_DOWN, gripper_closed=True,
                          tolerance_m=0.015, tolerance_rad=0.1, max_steps=40)
    opening = robot.opening(arm)
    measured = {"arm": arm, "opening": round(opening, 3), "descend_error_m": descend["measured"]["error_m"],
                "lift_error_m": lift["measured"]["error_m"]}
    if opening <= EMPTY_OPENING:
        return {"ok": False, "measured": measured,
                "why": "the gripper closed on nothing; locate the object again and retry at the new position"}
    if not lift["ok"]:
        return {"ok": False, "measured": measured, "why": "fingers are occupied but the lift target was not reached"}
    return {"ok": True, "measured": measured, "why": "object held and lifted"}


def pick_up_object(robot, name, lift_m=0.15, height_adjust_m=0.0, arm=None):
    """Find and lift the named object; adjust closing height in metres or choose left/right arm on retry."""
    where = perception.locate_object(robot, name, arm=arm or "right")
    if not where["ok"]:
        return where
    result = pick_up(robot, where["measured"]["x"], where["measured"]["y"], arm=arm, lift_m=lift_m,
                     height_adjust_m=height_adjust_m)
    result["measured"]["located"] = where["measured"]
    return result
