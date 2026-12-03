"""Grasp skills. Top-down pose and grasp height come from a successful native RoboDojo episode
(link6 quaternion about [0.5, -0.5, 0.5, 0.5], closing at z 0.94-0.96 over blocks on the table)."""
import arm_geometry
import camera
import grasp_geometry
import perception
import wrist_outline
from math import hypot

TOP_DOWN = [0.5, -0.5, 0.5, 0.5]
GRASP_DZ = 0.17          # link6 height above the table when the fingers close
APPROACH_DZ = 0.27       # link6 height above the table before descending
EMPTY_OPENING = 0.02     # measured opening at or below this after closing means nothing is held


def pick_up(robot, x, y, arm=None, lift_m=0.15, height_adjust_m=0.0, long_axis=None):
    """Grasp at a measured world (x,y) and lift the object by at least lift_m metres."""
    return _pick_up(robot, x, y, arm, lift_m, height_adjust_m, long_axis)


def _lift_with_contact(robot, arm, lift_m, down):
    """Load the closed grasp gradually; stop the lift when the measured fingers become empty."""
    position, _ = robot.pose(arm)
    start_z = float(position[2])
    xyz = [float(value) for value in position]
    reference = start_z
    empty_samples = 0
    previous_height = start_z
    stalled = 0
    rise = 0.0
    # The controller runs at 25 Hz. Limit commanded speed to 7.5 cm/s as the
    # object takes its weight, then 15 cm/s once it has cleared the support.
    for _ in range(min(90, robot.remaining_steps)):
        increment = 0.003 if rise < 0.03 else 0.006
        if empty_samples == 0:
            reference = min(start_z + lift_m + 0.012, reference + increment,
                            previous_height + 0.022)
        xyz[2] = reference
        robot.step({arm: dict(position=xyz, quaternion_wxyz=down,
                              gripper_closed=True, gripper_opening=0.0)})
        height = float(robot.pose(arm)[0][2])
        opening = robot.opening(arm)
        rise = height - start_z
        empty_samples = empty_samples + 1 if opening <= EMPTY_OPENING else 0
        stalled = stalled + 1 if height < previous_height + 0.0003 else 0
        previous_height = height
        if empty_samples >= 2 or (rise >= lift_m and not empty_samples) or stalled >= 12:
            break
    return rise, empty_samples >= 2


def _pick_up(robot, x, y, arm, lift_m, height_adjust_m, long_axis, name=None, head_pixel=None, site=None):
    requested_rise = lift_m
    # The bottom of an object can trail the fingers as the object settles during lifting.
    lift_m += min(.03,.25*max(0.,lift_m))
    if not isinstance(height_adjust_m, (int, float)) or not -0.025 <= height_adjust_m <= 0.05:
        return {"ok": False, "measured": {}, "why": "set height_adjust_m between -0.025 and 0.05 metres"}
    if not (-0.55 <= x <= 0.55 and -0.30 <= y <= 0.20):
        return {"ok": False, "measured": {"x": x, "y": y}, "why": "target is outside the reachable table area"}
    arm = arm or ("right" if x >= 0 else "left")
    if arm not in ("left", "right"):
        return {"ok": False, "measured": {}, "why": "arm must be 'left' or 'right'"}
    # The standard pose closes along world x. Rotate around vertical for a target elongated along x.
    down = [2**-0.5, 0.0, 2**-0.5, 0.0] if long_axis == "HORIZONTAL" else TOP_DOWN
    z0 = camera.TABLE_Z
    close_z = z0 + GRASP_DZ + height_adjust_m
    approach_z = z0+APPROACH_DZ
    raised = False
    rounded = site is not None and "round_center" in site
    if rounded:
        x,y,center_z = site["round_center"]
        down = site["quaternion"]
        # Put the middle of the finger pad at the observed equator.
        close_z = arm_geometry.FINGER_LENGTH + max(z0+.002,center_z-.007+height_adjust_m)
        approach_z = max(approach_z,center_z+site["width_m"]/2+arm_geometry.FINGER_LENGTH+.035)
    elif site:
        down = site["quaternion"]
        pixel = site["pixel"]
        view = f"cam_{arm}_wrist"
        def site_surface():
            images = robot.images()
            if view not in images:
                return None
            point = camera.match_surface(images["cam_high"],images[view],robot.pose(arm),pixel)
            if point is None:
                point = camera.match_nearby_surface(images["cam_high"],images[view],robot.pose(arm),pixel)
            return point
        raised = site.get("independent_depth_confirmed",False)
        point = camera.backproject(*pixel,site["surface_z"]) if raised else site_surface()
        if point is None:
            point = camera.backproject(*pixel,z0+.012)
        x,y,surface = map(float,point)
        insertion = .018 if raised else min(.018,site["width_m"]/2)
        close_z = arm_geometry.FINGER_LENGTH + max(z0+.002, surface-insertion+height_adjust_m)
        approach_z = max(approach_z,surface+arm_geometry.FINGER_LENGTH+.035)
    joint_offset = 0 if arm == "left" else 7
    joints = robot.obs["states"][joint_offset:joint_offset+6]
    down, shift, geometry = arm_geometry.choose_grasp_pose(
        joints, robot.pose(arm), (x,y), approach_z, close_z, close_z+lift_m+.015, down, raised=raised)
    if raised and geometry["predicted_error_ratio"]>1:
        return {"ok":False,"measured":{"arm":arm,"geometry":geometry,"surface_z":site["surface_z"]},
                "why":"the measured high contact and lift exceed this arm's reach; choose another visible contact or arm"}
    # Tilting the fingers changes the wrist pose required for the same fingertip target.
    dx,dy,dz = map(float,shift)
    approach = robot.move_eef(arm, [x+dx, y+dy, approach_z+dz], down, gripper_closed=False,
                              tolerance_m=.025, tolerance_rad=.10, max_steps=min(95,robot.remaining_steps))
    if not approach["ok"]:
        return {"ok": False, "measured": {"approach": approach["measured"], "arm": arm, "geometry": geometry},
                "why": f"approach stopped with the {arm} arm; check residual and remaining steps before changing arm"}
    correction = None
    first_outline = None
    if rounded:
        def visible_outline():
            rgb = robot.images().get(f"cam_{arm}_wrist")
            if rgb is None:
                return None
            return wrist_outline.estimate(rgb, robot.pose(arm), site["round_center"], site["width_m"]/2, camera)
        first_pose = robot.pose(arm)[0]
        first_outline = visible_outline()
    if site and not rounded:
        point = site_surface()
        if (point is not None and hypot(point[0]-x,point[1]-y)<=.12
                and (not raised or abs(float(point[2])-site["surface_z"])<=.020)):
            x,y,surface = map(float,point)
            close_z = arm_geometry.FINGER_LENGTH + max(z0+.002,surface-insertion+height_adjust_m)
            correction = {"x":x,"y":y,"surface_z":surface}
    elif not site and name and head_pixel is not None:
        point = perception._wrist_grasp_point(robot, name, arm, head_pixel)
        if point is not None and hypot(point[0] - x, point[1] - y) <= 0.05:
            x, y, surface_z = map(float, point)
            # The public X5 finger mesh ends 157.6 mm along the link6 approach axis.
            # Close midway up the estimated visible height, with a small table clearance.
            close_z = z0 + 0.1576 + max(0.002, (surface_z - z0) / 2 + height_adjust_m)
            correction = {"x": round(x, 3), "y": round(y, 3), "surface_z": round(surface_z, 3)}
    descend = robot.move_eef(arm, [x+dx, y+dy, close_z+dz], down, gripper_closed=False,
                             tolerance_m=0.01, tolerance_rad=0.08, max_steps=30)
    pos = robot.pose(arm)[0]
    aligned_above_target = (hypot(pos[0] - (x+dx), pos[1] - (y+dy)) <= 0.01
                            and 0 <= pos[2] - (close_z+dz) <= 0.025
                            and descend["measured"]["angle_rad"] <= 0.08)
    if not descend["ok"] and not aligned_above_target:
        return {"ok": False, "measured": descend["measured"],
                "why": "the fingers did not reach the closing pose; re-locate or change approach arm"}
    if first_outline is not None and robot.remaining_steps >= 30:
        second_outline = visible_outline()
        rotation = arm_geometry.orientation(down)
        target = wrist_outline.pad_target(first_outline, second_outline, first_pose, robot.pose(arm)[0],
                                          rotation, arm_geometry.FINGER_LENGTH, z0)
        if target is not None:
            alignment = robot.move_eef(arm, target, down, gripper_closed=False, tolerance_m=.003,
                                       tolerance_rad=.06, max_steps=10)
            if not alignment["ok"]:
                return {"ok":False, "measured":{"arm":arm,"pad_alignment":alignment["measured"]},
                        "why":"the fingers could not align to the observed target; inspect before closing"}
            correction = {"wrist_outline":second_outline, "pad_alignment":alignment["measured"]}
    robot.set_gripper(arm, closed=True, steps=12)
    if robot.opening(arm) <= EMPTY_OPENING:
        return {"ok": False, "measured": {"arm": arm, "opening": robot.opening(arm), "close_z": close_z},
                "why": "gripper closed on nothing; inspect the wrist view for alignment, re-locate, and lower closing height slightly if the target is flat"}
    # Use the measured grip pose. Otherwise the IK stopping tolerance can shorten the requested lift.
    held = robot.pose(arm)[0]
    start_z = float(held[2])
    lift_tolerance = 0.015
    if rounded:
        rise,lost = _lift_with_contact(robot,arm,lift_m,down)
        lift = {"ok":not lost and rise>=lift_m-.002,"measured":{"error_m":round(max(0.,lift_m-rise),4)}}
    else:
        lift = robot.move_eef(arm, [float(held[0]), float(held[1]), start_z + lift_m + lift_tolerance], down, gripper_closed=True,
                              tolerance_m=lift_tolerance, tolerance_rad=0.1, max_steps=40)
    # Briefly maintain the closed pose so that a transient contact does not count as a stable hold.
    if robot.opening(arm) > EMPTY_OPENING:
        robot.set_gripper(arm, closed=True, steps=min(5, robot.remaining_steps))
    opening = robot.opening(arm)
    measured = {"arm": arm, "opening": round(opening, 3), "rise_m": round(float(robot.pose(arm)[0][2])-start_z, 4),
                "requested_object_rise_m": requested_rise, "object_height_verified": False,
                "two_view_point": correction, "geometry": geometry,
                "descend_error_m": descend["measured"]["error_m"],
                "lift_error_m": lift["measured"]["error_m"]}
    if opening <= EMPTY_OPENING:
        return {"ok": False, "measured": measured,
                "why": "the gripper closed on nothing; locate the object again and retry at the new position"}
    if measured["rise_m"] < lift_m and not lift["ok"]:
        return {"ok": False, "measured": measured, "why": f"fingers occupied; keep the {arm} gripper closed and continue the lift vertically"}
    return {"ok": True, "measured": measured, "why": "fingers occupied after wrist lift; check the object's clearance in the current view"}


def pick_up_object(robot, name, lift_m=0.15, height_adjust_m=0.0, arm=None):
    """Locate a named object, choose its pinch site from camera views, then grasp and lift it."""
    where = perception.locate_object(robot, name)
    if not where["ok"]:
        return where
    selected_arm = arm or ("right" if where["measured"]["x"]>=0 else "left")
    site = grasp_geometry._from_view(robot,name,where["measured"]["pixel"],selected_arm,
                                     APPROACH_DZ-arm_geometry.FINGER_LENGTH-.02)
    axis = "MEASURED" if site else robot.vlm(
        f"Which direction is the long axis of the {name} on the table in this image? "
        "Choose HORIZONTAL, VERTICAL, or ROUND if no clear long axis. Answer with one word.",
        robot.png("cam_high")).strip().upper().strip(".")
    result = _pick_up(robot, where["measured"]["x"], where["measured"]["y"], arm, lift_m,
                      height_adjust_m, axis, name, where["measured"]["pixel"],site=site)
    measured = result["measured"]
    if (not result["ok"] and measured.get("opening", 1) <= EMPTY_OPENING
            and height_adjust_m > -0.025 and robot.remaining_steps >= 35):
        slipped = measured.get("rise_m", 0) > 0.04
        was_round = site is not None and "round_center" in site
        sight = None if slipped or was_round else perception.inspect_grasp(robot, measured["arm"], name)
        if slipped or was_round or sight["measured"].get("flat_centered"):
            # Bisect the remaining allowed vertical travel after a verified empty closure.
            lower = height_adjust_m if was_round else (height_adjust_m - 0.025) / 2
            fresh = perception.locate_object(robot, name)
            if fresh["ok"]:
                where = fresh
            retry_site = None
            if was_round:
                if fresh["ok"]:
                    retry_site = grasp_geometry._from_view(robot,name,where["measured"]["pixel"],measured["arm"],
                                                           APPROACH_DZ-arm_geometry.FINGER_LENGTH-.02)
                if retry_site is None:
                    measured["initial_pinch_site"] = site
                    result["why"] = "grip empty; a fresh camera view is needed to locate a stable contact on the moved object"
                    return result
            retry = _pick_up(robot, where["measured"]["x"], where["measured"]["y"], measured["arm"],
                             lift_m, lower, axis, name, where["measured"]["pixel"], site=retry_site)
            retry["measured"]["retry_height_adjust_m"] = lower
            if retry_site:
                retry["measured"]["retry_pinch_site"] = retry_site
            if sight is not None:
                retry["measured"]["wrist_view"] = sight["measured"]["wrist_view"]
            result = retry
    result["measured"]["observed_axis"] = axis
    if site:
        result["measured"]["initial_pinch_site"] = site
    result["measured"]["located"] = where["measured"]
    return result
