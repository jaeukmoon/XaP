"""Return contract for every skill: {'ok': bool, 'measured': dict, 'why': str}."""


def ok(why="", **measured):
    return {"ok": True, "measured": measured, "why": why}


def refuse(why, **measured):
    """Precondition failed: nothing moved. `why` must say what the router should change."""
    return {"ok": False, "measured": measured, "why": why}


def failed(why, **measured):
    """The action ran but its check did not confirm the step."""
    return {"ok": False, "measured": measured, "why": why}
