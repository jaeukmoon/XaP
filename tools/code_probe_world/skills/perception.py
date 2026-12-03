"""Fake perception for the router code probe."""


def locate_object(robot, name):
    """Find a named object. measured: {"x": float, "y": float}"""
    return robot.locate_object(name)
