"""Fake grasping for the router code probe."""


def pick_up(robot, x, y, arm="right", height_adjust_m=0.0):
    """Grasp and lift at (x, y). measured: {"opening": float}"""
    return robot.pick_up(x, y, arm, height_adjust_m)
