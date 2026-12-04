"""Shared motion primitives on the native robot API (world frame, metres). Reviewers grow this file."""


def move_arm_to(robot, arm, x, y, z, gripper_closed=None):
    """Move one end-effector to a world-frame point, keeping its orientation."""
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "arm must be 'left' or 'right'"}
    return robot.move_eef(arm, [x, y, z], gripper_closed=gripper_closed)


def move_arm_by(robot, arm, dx=0.0, dy=0.0, dz=0.0, gripper_closed=None):
    """Shift by up to 0.15 m per axis. Pass gripper_closed=true to maintain a loaded pinch."""
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "arm must be 'left' or 'right'"}
    if max(abs(dx), abs(dy), abs(dz)) > 0.15:
        return {"ok": False, "measured": {}, "why": "offset larger than 0.15 m; split the move into smaller calls"}
    position, _ = robot.pose(arm)
    return robot.move_eef(arm, [position[0] + dx, position[1] + dy, position[2] + dz],
                          gripper_closed=gripper_closed)


def open_gripper(robot, arm):
    """Open one gripper fully."""
    return robot.set_gripper(arm, closed=False)


def close_gripper(robot, arm):
    """Close one gripper; check measured opening to see whether something is held."""
    return robot.set_gripper(arm, closed=True)


def where_are_arms(robot):
    """Report both end-effector positions and gripper openings without moving."""
    measured = {arm: {"position": robot.pose(arm)[0].round(4).tolist(), "opening": round(robot.opening(arm), 3)}
                for arm in ("left", "right")}
    return {"ok": True, "measured": measured, "why": "current state"}
