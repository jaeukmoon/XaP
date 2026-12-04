"""Task-independent observation and actuation through the public robot interface."""
import json
import re
import struct
import zlib

import numpy as np

# The grasp point is the middle between the finger pads. Read from the head camera view of the open gripper
# at the start pose with the fixed calibration: the fingertips appear 0.16 m ahead of the wrist link along
# its forward axis, the middle of the pads about 0.15 m.
GRASP_AHEAD_M = 0.15
POINTING = {"forward": [0.70711, 0.0, 0.0, 0.70711], "down": [0.5, -0.5, 0.5, 0.5]}


def _forward(wxyz):
    """Unit vector the gripper points along, in the world frame."""
    w, x, y, z = np.asarray(wxyz, float) / np.linalg.norm(wxyz)
    return np.array([1 - 2*(y*y + z*z), 2*(x*y + w*z), 2*(x*z - w*y)])


def arm_state(robot, arm):
    """Read one arm. measured: position [x, y, z] of the grasp point between the fingers, pointing [x, y, z] direction, opening (0 closed to 1 open)."""
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "select left or right"}
    wrist, wxyz = robot.pose(arm)
    forward = _forward(wxyz)
    return {"ok": True, "measured": {"position": (wrist + GRASP_AHEAD_M * forward).round(4).tolist(),
                                     "pointing": forward.round(3).tolist(), "opening": robot.opening(arm)},
            "why": "measured arm state"}


def move_arm(robot, arm, x, y, z, pointing=None):
    """Move the grasp point between the fingers of one arm to a point in metres; pointing "down" or "forward" turns the gripper, left out it keeps its direction. measured: position, error_m, steps."""
    if arm not in ("left", "right") or pointing not in (None, *POINTING):
        return {"ok": False, "measured": {}, "why": 'select left or right; pointing is "down", "forward" or left out'}
    wxyz = POINTING[pointing] if pointing else robot.pose(arm)[1].tolist()
    forward = _forward(wxyz)
    moved = robot.move_eef(arm, (np.array([x, y, z], float) - GRASP_AHEAD_M * forward).tolist(), quaternion_wxyz=wxyz)
    if "position" in moved["measured"]:
        moved["measured"]["position"] = (np.asarray(moved["measured"]["position"]) + GRASP_AHEAD_M * forward).round(4).tolist()
    return moved


def set_gripper(robot, arm, closed):
    """Open or close one gripper. measured: opening (0 closed to 1 open; above 0 after closing means something is held)."""
    if arm not in ("left", "right") or not isinstance(closed, bool):
        return {"ok": False, "measured": {}, "why": "select left or right and a boolean closed value"}
    return robot.set_gripper(arm, closed)


def inspect_view(robot, camera, question):
    """Ask the vision model a question about cam_high, cam_left_wrist or cam_right_wrist. measured: answer (text)."""
    if robot.vlm is None or camera not in robot.images():
        return {"ok": False, "measured": {}, "why": "select an available RGB view with vision enabled"}
    answer = robot.vlm(question, robot.png(camera))
    return {"ok": True, "measured": {"answer": answer}, "why": "visual estimate"}


def _png(rgb):
    def chunk(tag, data):
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    height, width = rgb.shape[:2]
    rows = b"".join(b"\x00" + np.ascontiguousarray(rgb[row, :, :3]).tobytes() for row in range(height))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def _pointed(robot, target, png):
    """The model's point for `target` as fractions of the picture's width and height, or None."""
    reply = robot.vlm(f"Point at {target}. Return JSON with point_2d as [x, y] on a 0 to 1000 scale. "
                      "Return null if it is not visible.", png)
    for block in re.findall(r"\{[^{}]*\}", reply):
        try:
            x, y = (float(n) for n in json.loads(block)["point_2d"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= x <= 1000 and 0 <= y <= 1000:
            return x / 1000, y / 1000
    return None


def _ends(robot, camera, target):
    """Pixels of the two ends of a thing's longest side in one camera, or None when the model gives no two points."""
    if robot.vlm is None or camera not in robot.images():
        return None
    height, width = robot.images()[camera].shape[:2]
    reply = robot.vlm(f"Point at the two ends of the longest side of {target}. Return JSON with points_2d as "
                      "[[x1, y1], [x2, y2]] on a 0 to 1000 scale. Return null if it is not visible.", robot.png(camera))
    pairs = [(float(x), float(y)) for x, y in
             re.findall(r"\[\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]", reply)]
    pairs = [(x, y) for x, y in pairs if 0 <= x <= 1000 and 0 <= y <= 1000]
    if len(pairs) < 2:
        return None
    return [(x / 1000 * (width - 1), y / 1000 * (height - 1)) for x, y in pairs[:2]]


def _point_at(robot, camera, target, refine=True):
    """Get the pixel of a described thing in one camera, read by the vision model. measured: u, v."""
    if robot.vlm is None or camera not in robot.images() or not isinstance(target, str) or not target.strip():
        return {"ok": False, "measured": {}, "why": "select an available RGB view with vision enabled and describe the thing"}
    image = robot.images()[camera]
    height, width = image.shape[:2]
    coarse = _pointed(robot, target, robot.png(camera))
    if coarse is None:
        return {"ok": False, "measured": {}, "why": f"the vision model did not find {target} in {camera}"}
    u, v = coarse[0] * (width - 1), coarse[1] * (height - 1)
    measured = {"u": round(u, 1), "v": round(v, 1), "refined": False}
    if refine:
        left = int(min(max(u - width / 6, 0), width - width // 3))
        top = int(min(max(v - height / 6, 0), height - height // 3))
        crop = image[top:top + height // 3, left:left + width // 3]
        fine = _pointed(robot, target, _png(crop.repeat(3, axis=0).repeat(3, axis=1)))
        if fine is not None:
            measured = {"u": round(left + fine[0] * (width // 3 - 1), 1), "v": round(top + fine[1] * (height // 3 - 1), 1),
                        "refined": True, "coarse_u": round(u, 1), "coarse_v": round(v, 1)}
    return {"ok": True, "measured": measured, "why": "visual estimate; check it against a second view when it matters"}
