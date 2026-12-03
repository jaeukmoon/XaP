"""Fake arm motion for the router code probe."""


def move_arm_to(robot, arm, x, y, z):
    """Move one gripper to a world point (metres). Carrying height is z=0.95."""
    return robot.move_arm_to(arm, x, y, z)


def move_arm_by(robot, arm, dx=0.0, dy=0.0, dz=0.0):
    """Shift one gripper by an offset, at most 0.15 m per call."""
    return robot.move_arm_by(arm, dx, dy, dz)


def open_gripper(robot, arm):
    """Open one gripper; a held object drops straight down."""
    return robot.open_gripper(arm)


def where_are_arms(robot):
    """measured: {"left": [x, y, z], "right": [x, y, z]}"""
    return robot.where_are_arms()
