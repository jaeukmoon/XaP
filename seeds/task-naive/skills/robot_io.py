"""Task-independent observation and actuation through the public robot interface."""

def arm_state(robot, arm):
    """Read the measured arm position, orientation and gripper opening."""
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "select left or right"}
    position, orientation = robot.pose(arm)
    return {"ok": True, "measured": {"position": position.tolist(), "wxyz": orientation.tolist(),
                                     "opening": robot.opening(arm)}, "why": "measured arm state"}


def move_arm(robot, arm, x, y, z, wxyz=None):
    """Move to a point in metres with an optional end-effector orientation."""
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "select left or right"}
    return robot.move_eef(arm, [x, y, z], quaternion_wxyz=wxyz)


def set_gripper(robot, arm, closed):
    """Open or close the selected gripper and read its resulting opening."""
    if arm not in ("left", "right") or not isinstance(closed, bool):
        return {"ok": False, "measured": {}, "why": "select left or right and a boolean closed value"}
    return robot.set_gripper(arm, closed)


def inspect_view(robot, camera, question):
    """Ask the same vision-language model a question about one current RGB view."""
    if robot.vlm is None or camera not in robot.images():
        return {"ok": False, "measured": {}, "why": "select an available RGB view with vision enabled"}
    answer = robot.vlm(question, robot.png(camera))
    return {"ok": True, "measured": {"answer": answer}, "why": "visual estimate"}
