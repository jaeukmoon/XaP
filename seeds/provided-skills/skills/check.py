"""Checks the router can ask for after an action, instead of trusting that it worked.

Camera-only rewrites of GaP verifying-grasps (the jaw gap after closing is not the mechanical stop) and
verifying-placement (look again after the release).
"""
import manipulate


def holding(robot, arm):
    """Tell whether one gripper holds something, from how far its jaws closed. measured: holding (True or False), opening."""
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "select left or right"}
    opening = round(robot.opening(arm), 3)
    held = manipulate.EMPTY_OPENING < opening < manipulate.OPEN_OPENING
    why = "the jaws stopped on something" if held else ("the gripper is open" if opening >= manipulate.OPEN_OPENING else
                                                         "the jaws closed fully: nothing is held")
    return {"ok": True, "measured": {"holding": held, "opening": opening}, "why": why}


def placed(robot, target, destination):
    """Ask the vision model whether a described thing now rests on or in a described place, in the head picture. measured: placed (True or False), answer."""
    if robot.vlm is None:
        return {"ok": False, "measured": {}, "why": "vision is not enabled"}
    answer = robot.vlm(f"Look at {destination}. Is {target} resting on it or inside it now? "
                       "Answer yes or no first, then one short reason.", robot.png("cam_high")).strip()
    verdict = answer.lower().lstrip("*# \n").startswith("yes")
    return {"ok": True, "measured": {"placed": verdict, "answer": answer[:200]},
            "why": "visual estimate; an arm in front of the place hides it, so move that arm home first"}
