"""Measure where a described thing is, from the head camera and one wrist camera. No depth is used."""
import camera_calibration
import robot_io


def locate(robot, target):
    """Get the world position of a described thing from the head camera and a wrist camera; an arm moves to look only when no wrist camera sees it yet. measured: point [x, y, z], nearest_arm, ray_gap_m, arm_moved."""
    far = robot_io._point_at(robot, "cam_high", target)
    if not far["ok"]:
        return far
    head = far["measured"]
    measured = {"head_pixel": [head["u"], head["v"]], "arm_moved": None}

    def two_views(camera, limit):
        near = robot_io._point_at(robot, camera, target)
        if not near["ok"]:
            return None, f"{target} was seen by the head camera but not by {camera}"
        found = camera_calibration._triangulate(robot, "cam_high", head["u"], head["v"],
                                                camera, near["measured"]["u"], near["measured"]["v"])
        if found["ok"] and found["measured"]["ray_gap_m"] > limit:
            return None, f"the head camera and {camera} did not agree on {target}"
        if not found["ok"]:
            return None, found["why"]
        point = found["measured"]["point"]
        return {**measured, **found["measured"], "nearest_arm": "left" if point[0] < 0 else "right"}, found["why"]

    side = "left" if camera_calibration._pixel_ray(robot, "cam_high", head["u"], head["v"])["measured"]["direction"][0] < 0 \
        else "right"
    for camera in (f"cam_{side}_wrist", f"cam_{'left' if side == 'right' else 'right'}_wrist"):
        found, why = two_views(camera, 0.015)  # the wrist cameras as they are: costs no steps
        if found:
            return {"ok": True, "measured": found, "why": why}
    # A wrist view needs a first guess of the height; the wide wrist picture forgives a guess 0.1 m off.
    guess = camera_calibration._pixel_ray(robot, "cam_high", head["u"], head["v"],
                                          plane_z=float(robot.pose(side)[0][2]) - 0.15)
    if not guess["ok"]:
        return {"ok": False, "measured": measured, "why": f"no wrist camera sees {target}, and {guess['why']}"}
    why = f"the {side} arm could not reach a view of {target}"
    for elevation in (60.0, 45.0):
        view = camera_calibration._wrist_view_pose(robot, side, *guess["measured"]["point_on_plane"],
                                                   elevation_deg=elevation)["measured"]
        if not robot.move_eef(side, view["position"], quaternion_wxyz=view["wxyz"])["ok"]:
            continue
        measured["arm_moved"] = side
        found, why = two_views(f"cam_{side}_wrist", 0.03)
        if found:
            return {"ok": True, "measured": found, "why": why}
    return {"ok": False, "measured": measured, "why": why}
