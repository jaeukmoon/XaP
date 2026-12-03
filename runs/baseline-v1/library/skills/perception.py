"""Perception skills: find objects in the head camera image with the VLM, then map pixels to the table."""
import re

import camera


def inspect_grasp(robot, arm, name):
    """Inspect an empty or uncertain grasp using the selected wrist RGB image and finger opening."""
    if arm not in ("left", "right") or robot.vlm is None:
        return {"ok": False, "measured": {}, "why": "choose left or right and configure the vision model"}
    image_key = f"cam_{arm}_wrist"
    if image_key not in robot.images():
        return {"ok": False, "measured": {}, "why": "this wrist view is unavailable; re-locate from the head"}
    opening = robot.opening(arm)
    observation = robot.vlm(f"Inspect the visible grasp area of the {name} in this wrist image. Choose one "
                            "label: FLAT_CENTERED (thin and aligned under the fingers), OFF_CENTER, "
                            "BULKY_CENTERED, or UNCLEAR. Reply with the label only.", robot.png(image_key))
    label = observation.strip().upper().strip(".")
    return {"ok": True, "measured": {"arm": arm, "opening": round(opening, 3), "wrist_view": observation[:350],
                                     "flat_centered": label == "FLAT_CENTERED"},
            "why": "a visibly centered thin target and fully closed fingers support a lower closing height"}

POINT = re.compile(r'"point_2d"\s*:\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]')


def _wrist_grasp_point(robot, name, arm, head_pixel):
    view = f"cam_{arm}_wrist"
    if view not in robot.images():
        return None
    reply = robot.vlm(f"Locate the center of the {name} in this wrist-camera image. If identifiable, "
                      'return {"point_2d":[x,y]} in 0..1000 coordinates. Otherwise reply UNCLEAR.',
                      robot.png(view))
    match = POINT.search(reply) or re.fullmatch(r"\s*\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]\s*", reply)
    if not match:
        return None
    coords = [float(match[1]), float(match[2])]
    if not all(0 <= c <= 1000 for c in coords):
        return None
    return camera.triangulate_grasp(head_pixel, robot.pose(arm), camera.from_normalized(*coords))


def locate_object(robot, name, height_m=0.02):
    """Find a named object in the head camera; returns its table position x, y in metres (world frame)."""
    if robot.vlm is None:
        return {"ok": False, "measured": {}, "why": "no vision model is configured for perception skills"}
    reply = robot.vlm(f"Locate the {name}. Output its center as JSON {{\"point_2d\": [x, y]}}.", robot.png("cam_high"))
    match = POINT.search(reply)
    if not match:
        return {"ok": False, "measured": {"reply": reply[:200]},
                "why": f"could not find '{name}' in the head image; check the object name in the instruction"}
    u, v = camera.from_normalized(float(match[1]), float(match[2]))
    point = camera.backproject(u, v, camera.TABLE_Z + height_m)
    measured = {"x": round(float(point[0]), 3), "y": round(float(point[1]), 3), "pixel": [round(u), round(v)]}
    return {"ok": True, "measured": measured, "why": f"{name} is at x={measured['x']}, y={measured['y']}"}
