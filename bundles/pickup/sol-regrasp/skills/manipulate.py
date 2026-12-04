"""Pick up described objects using calibrated RGB and measured arm state."""
import json
import re

import numpy as np

import camera_calibration
import measure
import robot_io


# The practice traces show a useful view at 0.10 m and a blocked descent within 0.02 m.
# Use the existing two-view gap limit to change the hover height if the first view fails.
HOVER_CLEARANCE_M = 0.10
HOVER_ADJUSTMENT_M = 0.03
CONTACT_CLEARANCE_M = 0.02
MOVE_TOLERANCE_M = 0.005  # Public move_eef position tolerance.
GRIPPER_STEPS = 15  # Measured close duration in the practice traces.
PINCH_SEATING_M = 2 * MOVE_TOLERANCE_M
CLOSING_RISE_M = 2 * MOVE_TOLERANCE_M
LIFT_RESERVE_M = 0.05


def _move_down(robot, arm, point, closed, yaw=0.0):
    wxyz = robot_io.POINTING["down"]
    if yaw:
        c, s = np.cos(yaw / 2), np.sin(yaw / 2)
        w, x, y, z = wxyz
        wxyz = [float(value) for value in (c*w - s*z, c*x - s*y, c*y + s*x, c*z + s*w)]
    wrist = np.asarray(point) - robot_io.GRASP_AHEAD_M * robot_io._forward(wxyz)
    return robot.move_eef(arm, wrist.tolist(), quaternion_wxyz=wxyz, gripper_closed=closed)


def _cross_body_yaw(robot, wrist, target, height):
    """Estimate a cross-body pinch direction from a raised rigid body's wrist RGB axis."""
    reply = robot.vlm(
        f"Look at {target}. Only if it has an elongated, raised, solid body with two opposed "
        "side walls a gripper can pinch, mark two widely separated points at the same height "
        "along the lengthwise centerline of that body. Ignore wheels and attachments. "
        "For thin, hollow, rounded, or irregular shapes without such a body, return null. "
        'Return JSON {"axis_2d": [[x1, y1], [x2, y2]]} on a 0 to 1000 image scale '
        'or {"axis_2d": null}.',
        robot.png(wrist),
    )
    for block in re.findall(r"\{[^{}]*\}", reply):
        try:
            ends = json.loads(block)["axis_2d"]
            (x1, y1), (x2, y2) = ends
        except (KeyError, TypeError, ValueError):
            continue
        if not all(camera_calibration._finite(n) and 0 <= n <= 1000 for n in (x1, y1, x2, y2)):
            continue
        rays = [camera_calibration._pixel_ray(robot, wrist, x * 639 / 1000, y * 479 / 1000, plane_z=height)
                for x, y in ((x1, y1), (x2, y2))]
        if not all(ray["ok"] for ray in rays):
            continue
        start, end = (np.asarray(ray["measured"]["point_on_plane"][:2]) for ray in rays)
        dx, dy = end - start
        if np.hypot(dx, dy) < CONTACT_CLEARANCE_M or abs(dx) <= abs(dy):
            continue
        # Down closes along world X. Turn by the shortest yaw to pinch across the body.
        return float((np.arctan2(dy, dx) % np.pi) - np.pi / 2)
    return 0.0


def _hover_colors(rgb):
    rgb = np.asarray(rgb[..., :3], dtype=float) / 255
    red, green, blue = np.moveaxis(rgb, -1, 0)
    return np.stack((0.65 * rgb.mean(axis=-1), 0.5 * (red - green), 0.5 * (green - blue)), axis=-1)


def _hover_component(foreground, seed, colors=None):
    """Follow a connected region, with an optional color step limit."""
    region = np.zeros_like(foreground)
    region[seed] = True
    pending = [seed]
    while pending:
        y, x = pending.pop()
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if not (0 <= ny < region.shape[0] and 0 <= nx < region.shape[1]):
                continue
            if not foreground[ny, nx] or region[ny, nx]:
                continue
            if colors is not None:
                delta = colors[y, x] - colors[ny, nx]
                if delta @ delta >= 0.20 ** 2:
                    continue
            region[ny, nx] = True
            pending.append((ny, nx))
    return region


def _hover_patch(colors, u, v):
    """Find a connected head-view surface and its immediate surround from a semantic seed."""
    height, width = colors.shape[:2]
    left, right = max(0, round(u) - 48), min(width, round(u) + 49)
    top, bottom = max(0, round(v) - 48), min(height, round(v) + 49)
    patch = colors[top:bottom, left:right]
    border = np.concatenate((patch[0], patch[-1], patch[:, 0], patch[:, -1]))
    background = np.median(border, axis=0)
    border_distance = np.linalg.norm(border - background, axis=-1)
    contrast = max(0.08, np.percentile(border_distance, 60) + 0.035)
    foreground = np.linalg.norm(patch - background, axis=-1) > contrast

    rows, cols = np.indices(foreground.shape)
    distance = (cols + left - u) ** 2 + (rows + top - v) ** 2
    row, col = np.unravel_index(np.argmin(np.where(foreground, distance, np.inf)), foreground.shape)
    if not foreground[row, col] or distance[row, col] > 14 ** 2:
        return None
    region = _hover_component(foreground, (row, col), patch)

    padded = np.pad(region, 3)
    surround = np.zeros_like(region)
    interior = region.copy()
    h, w = region.shape
    for dy, dx in ((-3, 0), (3, 0), (0, -3), (0, 3), (-2, -2), (-2, 2), (2, -2), (2, 2)):
        surround |= padded[3 + dy:3 + dy + h, 3 + dx:3 + dx + w]
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        interior &= padded[3 + dy:3 + dy + h, 3 + dx:3 + dx + w]

    # Use a fixed pixel grid so a different crop origin cannot change the samples.
    sample = (region | surround) & ((rows + top) % 2 == 0) & ((cols + left) % 2 == 0)
    inside = region[sample]
    if inside.sum() < 6 or (~inside).sum() < 6 or not interior[sample].any():
        return None
    pixels = np.column_stack((cols[sample] + left, rows[sample] + top))
    center = np.median(pixels[inside], axis=0)
    return pixels, patch[sample], inside, interior[sample], center


def _hover_chroma(rgb):
    rgb = np.asarray(rgb[..., :3], dtype=float)
    light = rgb.mean(axis=-1, keepdims=True)
    return np.concatenate((rgb / np.maximum(light, 1), light), axis=-1)


def _hover_material_support(samples, material):
    chroma_delta = samples[..., :3] - material[:3]
    light = np.clip((samples[..., 3] / max(material[3], 1) - 0.32) / 0.25, 0, 1)
    return np.exp(-np.sum(chroma_delta ** 2, axis=-1) / 0.09 ** 2) * light


def _hover_material_patch(colors, u, v):
    """Sample a seed-connected material and pairs on opposite sides of its boundary."""
    height, width = colors.shape[:2]
    x, y = round(u), round(v)
    window = colors[max(0, y - 4):y + 5, max(0, x - 4):x + 5]
    bright = window[..., 3] >= np.percentile(window[..., 3], 60)
    material = np.median(window[bright], axis=0)
    left, top = max(0, x - 46), max(0, y - 46)
    crop = colors[top:min(height, y + 47), left:min(width, x + 47)]
    foreground = _hover_material_support(crop, material) > 0.45
    rows, cols = np.indices(foreground.shape)
    pixels = np.stack((cols + left, rows + top), axis=-1)
    distance = np.sum((pixels - [u, v]) ** 2, axis=-1)
    nearest = np.argmin(np.where(foreground, distance, np.inf))
    if not foreground.flat[nearest] or distance.flat[nearest] > 100:
        return None
    region = _hover_component(foreground, np.unravel_index(nearest, foreground.shape))

    padded = np.pad(region, 3)
    h, w = region.shape

    def shifted(dy, dx):
        return padded[3 + dy:3 + dy + h, 3 + dx:3 + dx + w]

    interior = region.copy()
    boundaries = []
    in_crop = (rows >= 4) & (rows < h - 4) & (cols >= 4) & (cols < w - 4)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        interior &= shifted(2 * dy, 2 * dx)
        outside_light = np.roll(crop[..., 3], (-3 * dy, -3 * dx), axis=(0, 1))
        edge = (in_crop & region & shifted(-2 * dy, -2 * dx) & ~shifted(3 * dy, 3 * dx)
                & (outside_light > 45) & ((pixels.sum(axis=-1) % 3) == 0))
        boundaries.append(np.stack((pixels[edge] - [dx, dy], pixels[edge] + [3 * dx, 3 * dy]), axis=1))
    edges = np.concatenate(boundaries).reshape(-1, 2)
    core = pixels[interior]
    if len(core) < 12 or len(edges) < 16:
        return None
    center = np.median(core, axis=0)
    core = core[((core % 2) == 0).all(axis=1)]
    if len(core) < 6:
        return None
    samples = np.concatenate((core, edges))
    inside = np.arange(len(samples)) < len(core)
    return (samples, colors[samples[:, 1], samples[:, 0]], inside, inside, center), material


def _hover_head_seed(robot, wrist, head_rgb, wrist_rgb, u, v):
    """Transfer a wrist hint to a head search seed using the RGB along its projected ray."""
    origin, ray = camera_calibration._ray(robot, wrist, u, v)
    head_origin, head_axes, focal = camera_calibration._camera(robot, "cam_high")
    points = origin + np.linspace(0.025, 0.65, 240)[:, None] * ray
    local = (points - head_origin) @ head_axes
    distance = -local[:, 2]
    uv = [320, 240] + local[:, :2] * [focal, -focal] / np.maximum(distance[:, None], 1e-6)
    h, w = head_rgb.shape[:2]
    visible = (distance > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w - 1) & (uv[:, 1] >= 0) & (uv[:, 1] < h - 1)
    uv = uv[visible]
    if not len(uv):
        return None
    x, y = np.rint(uv).astype(int).T
    a, b = round(u), round(v)
    patch = wrist_rgb[max(0, b - 2):b + 3, max(0, a - 2):a + 3, :3]
    reference = np.median(patch, axis=(0, 1))
    colors = _hover_chroma(head_rgb[y, x])
    material = _hover_chroma(reference)
    difference = np.linalg.norm(colors[:, :3] - material[:3], axis=-1)
    difference += 0.18 * np.abs(colors[:, 3] / max(material[3], 1) - 1)
    best = difference.argmin()
    return uv[best].tolist() if difference[best] < 0.15 else None


def _hover_registered_point(robot, wrist, patch, wrist_colors, material=None):
    """Register a head patch to wrist RGB by projecting locally planar surface hypotheses."""
    pixels, reference, inside, interior, center = patch
    head_origin, head_axes, head_focal = camera_calibration._camera(robot, "cam_high")
    wrist_origin, wrist_axes, wrist_focal = camera_calibration._camera(robot, wrist)
    head_dirs = np.column_stack(((pixels[:, 0] - 320) / head_focal,
                                 (240 - pixels[:, 1]) / head_focal, -np.ones(len(pixels)))) @ head_axes.T
    wrist_dirs = head_dirs @ wrist_axes
    wrist_base = (head_origin - wrist_origin) @ wrist_axes
    height, width = wrist_colors.shape[:2]
    distance = np.sum((pixels - center) ** 2, axis=1)
    center_ray = head_dirs[distance.argmin()]
    if material is not None:
        center_ray = head_axes @ [(center[0] - 320) / head_focal, (240 - center[1]) / head_focal, -1]
        outer_reference = reference[~inside][1::2, :3]

    def plane(slope_x, slope_y):
        normal = np.array([-slope_x, -slope_y, 1.0])
        # Compare tilts at the same height on the central head ray.
        denominator = head_dirs @ normal
        scale = np.divide(center_ray @ normal, center_ray[2] * denominator,
                          out=np.zeros_like(denominator), where=np.abs(denominator) > 1e-8)
        return wrist_dirs * scale[:, None], scale * head_dirs[:, 2] > 0

    def project(z, basis):
        directions, forward = basis
        local = wrist_base + (z - head_origin[2]) * directions
        depth = -local[:, 2]
        uv = [320, 240] + local[:, :2] * [wrist_focal, -wrist_focal] / np.maximum(depth[:, None], 1e-6)
        return uv, (z < head_origin[2]) & forward & (depth >= 0.025) & (depth <= 0.65)

    def agreement(uv, visible):
        u, v = uv.T
        visible = visible & (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
        u = np.where(visible, u, 0)
        v = np.where(visible, v, 0)
        x, y = u.astype(int), v.astype(int)
        wx, wy = (u - x)[:, None], (v - y)[:, None]
        upper = (1 - wx) * wrist_colors[y, x] + wx * wrist_colors[y, x + 1]
        lower = (1 - wx) * wrist_colors[y + 1, x] + wx * wrist_colors[y + 1, x + 1]
        samples = (1 - wy) * upper + wy * lower
        if material is not None:
            support = visible * _hover_material_support(samples, material)
            edges = support[~inside].reshape(-1, 2)
            edge_visible = visible[~inside].reshape(-1, 2).all(axis=1)
            outside = wrist_colors[y[~inside][1::2], x[~inside][1::2]]
            delta = outside[:, :3] - outer_reference
            surround = np.exp(-np.sum(delta ** 2, axis=-1) / 0.20 ** 2)
            surround *= np.clip((outside[:, 3] - 24) / 25, 0, 1)
            boundary = edge_visible * edges[:, 0] * (1 - edges[:, 1]) * surround
            return 0.80 * boundary.mean() + 0.20 * support[inside].mean(), support

        difference = samples - reference
        support = visible * np.exp(-np.sum(difference ** 2, axis=1) / 0.13 ** 2)
        # The surround helps resolve depth on untextured surfaces. Weight it less
        # because it can lie at another height or be occluded in the wrist image.
        score = 0.72 * support[inside].mean() + 0.28 * support[~inside].mean()
        return score, support

    if material is None:
        heights = wrist_origin[2] + np.arange(-0.55, 0.051, 0.004)
        slopes = (0.0, -0.25, 0.25)
        min_score, min_margin = 0.42, 0.012
    else:
        heights = wrist_origin[2] + np.arange(-0.48, 0.021, 0.002)
        slopes = (0.0, -0.25, 0.25, -0.5, 0.5)
        min_score, min_margin = 0.215, 0.009
    planes = [plane(sx, sy) for sx in slopes for sy in slopes]
    scores = np.array([[agreement(*project(z, basis))[0] for z in heights] for basis in planes])
    surface, peak = np.unravel_index(scores.argmax(), scores.shape)
    z = heights[peak]
    basis = planes[surface]
    separated = np.abs(heights - z) >= 0.015
    if scores[surface, peak] < min_score or scores[surface, peak] - scores[:, separated].max() < min_margin:
        return None

    # Refine along the epipolar line by changing height and across it by a small
    # image-space registration shift. This leaves a measured two-ray residual.
    direction = np.median(project(z + 0.001, basis)[0] - project(z - 0.001, basis)[0], axis=0)
    normal = np.array([-direction[1], direction[0]]) / max(np.linalg.norm(direction), 1e-6)
    best_score = -np.inf
    for dz in (0.0, -0.001, 0.001, -0.002, 0.002, -0.003, 0.003):
        uv, visible = project(z + dz, basis)
        for offset in (0, -1, 1, -2, 2, -3, 3):
            moved = uv + offset * normal
            score, support = agreement(moved, visible)
            if score > best_score:
                best_score, best_uv, best_support = score, moved, support
    min_support = 0.45 if material is None else 0.55
    eligible = interior & (best_support >= min_support)
    if best_support[inside].mean() < min_support - 0.05 or not eligible.any():
        return None
    landmark = np.argmin(np.where(eligible, distance, np.inf))
    return pixels[landmark].astype(float).tolist(), best_uv[landmark].tolist()


def _hover_match(robot, wrist, head_rgb, wrist_rgb, seed, prefer_seed=False):
    """Register a textured patch or a material boundary from a head-view seed."""
    patch = _hover_patch(_hover_colors(head_rgb), *seed)
    match = None
    if patch is not None:
        if prefer_seed:
            patch = (*patch[:-1], np.asarray(seed))
        match = _hover_registered_point(robot, wrist, patch, _hover_colors(wrist_rgb))
    if match is None:
        material_patch = _hover_material_patch(_hover_chroma(head_rgb), *seed)
        if material_patch is not None:
            patch, material = material_patch
            if prefer_seed:
                patch = (*patch[:-1], np.asarray(seed))
            match = _hover_registered_point(robot, wrist, patch, _hover_chroma(wrist_rgb), material)
    return match


def _hover_measurement(robot, wrist, target, prefer_seed=False):
    head_camera = "cam_high"
    images = robot.images()
    if wrist not in camera_calibration.CAMERAS[1:] or any(
        camera not in images or images[camera].ndim != 3
        or images[camera].shape[:2] != (480, 640) or images[camera].shape[2] < 3
        for camera in (head_camera, wrist)
    ):
        return {"ok": False, "measured": {}, "why": "hover measurement needs calibrated head and wrist RGB"}
    head_rgb, wrist_rgb = images[head_camera], images[wrist]
    head = robot_io._point_at(robot, head_camera, target)
    match = None
    if head["ok"]:
        seed = [head["measured"]["u"], head["measured"]["v"]]
        match = _hover_match(robot, wrist, head_rgb, wrist_rgb, seed, prefer_seed)
    if match is None:
        hint = robot_io._point_at(robot, wrist, target)
        if hint["ok"]:
            seed = _hover_head_seed(robot, wrist, head_rgb, wrist_rgb, hint["measured"]["u"], hint["measured"]["v"])
            if seed is not None:
                match = _hover_match(robot, wrist, head_rgb, wrist_rgb, seed, prefer_seed)
        elif not head["ok"]:
            return head

    if match is None:
        return {"ok": False, "measured": {}, "why": "no distinct head-to-wrist RGB correspondence at hover"}
    head_pixel, wrist_pixel = match
    result = camera_calibration._triangulate(robot, head_camera, *head_pixel, wrist, *wrist_pixel)
    result["measured"]["head_pixel"] = head_pixel
    return result



def _pinch_height(profiles, wrist_origin, head_camera, head_colors, material):
    """Find a height where both boundaries of a wrist profile agree in head RGB."""
    head_origin, head_axes, focal = head_camera
    h, w = head_colors.shape[:2]
    rays = profiles - wrist_origin
    # Move along wrist rays so a height change preserves the wrist observation.
    per_metre = rays / rays[..., 2:3]
    agreement = np.zeros(len(profiles))
    correction = np.zeros(len(profiles))
    for dz in (0.0, -0.005, 0.005, -0.01, 0.01, -0.015, 0.015, -0.02, 0.02):
        local = (profiles + dz * per_metre - head_origin) @ head_axes
        depth = -local[..., 2]
        uv = np.rint([320, 240] + local[..., :2] * [focal, -focal]
                     / np.maximum(depth[..., None], 1e-6)).astype(int)
        u, v = np.moveaxis(uv, -1, 0)
        visible = (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        samples = head_colors[v.clip(0, h - 1), u.clip(0, w - 1)]
        support = _hover_material_support(samples, material)
        interior = support[..., 1:4].min(axis=-1)
        exterior = 1 - support[..., [0, 4]].max(axis=-1)
        # Neighbouring lines prevent a single bright pixel from validating a pinch.
        lane_agreement = visible.all(axis=-1) * np.minimum(interior, exterior)
        score = np.median(lane_agreement, axis=-1) - 0.10 * abs(dz) / CONTACT_CLEARANCE_M
        better = score > agreement
        agreement[better] = score[better]
        correction[better] = dz
    return agreement, correction


def _opposed_pinch(robot, wrist, point, tried):
    """Find a pinch with opposed boundaries supported in both RGB views."""
    images = robot.images()
    rgb = images[wrist]
    origin, axes, focal = camera_calibration._camera(robot, wrist)
    if origin[2] - point[2] <= CONTACT_CLEARANCE_M:
        return None
    head_camera = camera_calibration._camera(robot, "cam_high")
    head_colors = _hover_chroma(images["cam_high"])
    pitch = MOVE_TOLERANCE_M / 2
    # The registration seed is a visible landmark, not necessarily a grasp.
    # Include adjacent sections of the same surface before committing to a close.
    search_cells = round((HOVER_CLEARANCE_M - 2 * MOVE_TOLERANCE_M) / pitch)
    edge_cells = 18
    side = np.arange(-search_cells - edge_cells, search_cells + edge_cells + 1)
    gx, gy = np.meshgrid(side, side)
    grid = np.stack((gx, gy, np.zeros_like(gx)), axis=-1) * pitch + point
    local = (grid - origin) @ axes
    depth = -local[..., 2]
    u = np.rint(320 + focal * local[..., 0] / np.maximum(depth, 1e-6))
    v = np.rint(240 - focal * local[..., 1] / np.maximum(depth, 1e-6))
    h, w = rgb.shape[:2]
    visible = (depth > 0) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
    colors = _hover_chroma(rgb[v.clip(0, h - 1).astype(int), u.clip(0, w - 1).astype(int)])
    near = visible & (gx * gx + gy * gy <= 9)
    if not near.any():
        return None
    core = colors[near]
    material = np.median(core[core[:, 3] >= np.median(core[:, 3])], axis=0)
    foreground = visible & (_hover_material_support(colors, material) > 0.35)
    distance = gx * gx + gy * gy
    seed = np.unravel_index(np.argmin(np.where(foreground, distance, np.inf)), foreground.shape)
    if not foreground[seed] or distance[seed] > 16:
        return None
    region = _hover_component(foreground, seed)

    # Require opposed boundaries on neighbouring lines so a corner or isolated
    # patch of color cannot be selected solely because its chord is short.
    centers = np.argwhere(region & (distance <= search_cells ** 2))
    offsets = np.arange(-edge_cells, edge_cells + 1)
    lanes = np.array([-2, 0, 2])
    options = []
    for yaw in np.deg2rad(np.arange(-90, 90, 15)):
        axis = np.array([np.sin(yaw), np.cos(yaw)])
        cross = np.array([axis[1], -axis[0]])
        span = np.rint(offsets[None, :, None] * axis + lanes[:, None, None] * cross).astype(int)
        samples = centers[:, None, None, :] + span
        in_grid = (samples >= 0).all(axis=-1) & (samples < len(side)).all(axis=-1)
        rows, cols = samples.clip(0, len(side) - 1).transpose(3, 0, 1, 2)
        supported = region[rows, cols]
        mid = len(offsets) // 2
        left = np.argmax(~supported[:, :, mid::-1], axis=-1)
        right = np.argmax(~supported[:, :, mid:], axis=-1)
        valid = (np.minimum(left, right).min(axis=1) >= 2) & (np.maximum(left, right).max(axis=1) <= mid - 3)
        valid &= (np.ptp(left, axis=1) <= 3) & (np.ptp(right, axis=1) <= 3)
        valid &= (np.abs(left - right).max(axis=1) <= 4)
        # Leave room past both contacts for the pads, and reject off-frame edges.
        margin = 3
        outer = ((offsets < -left[..., None]) & (offsets >= -left[..., None] - margin)
                 | (offsets > right[..., None]) & (offsets <= right[..., None] + margin))
        valid &= ((~foreground[rows, cols] & visible[rows, cols] & in_grid) | ~outer).all(axis=(1, 2))
        indices = np.flatnonzero(valid)
        if not len(indices):
            continue
        rows, cols = rows[indices], cols[indices]
        left, right = left[indices], right[indices]
        profile_slots = mid + np.stack((-left - 2, -left + 2, np.zeros_like(left),
                                        right - 2, right + 2), axis=-1)
        profiles = grid[np.take_along_axis(rows, profile_slots, axis=-1),
                        np.take_along_axis(cols, profile_slots, axis=-1)]
        agreement, dz = _pinch_height(profiles, origin, head_camera, head_colors, material)
        valid = agreement >= 0.40
        row, col = centers[indices].T
        rays = grid[row, col] - origin
        points = grid[row, col] + dz[:, None] * rays / rays[:, 2:3]
        valid &= np.linalg.norm(points - point, axis=1) <= HOVER_CLEARANCE_M
        for last_point, last_yaw, last_outcome in tried:
            angle = abs((yaw - last_yaw + np.pi / 2) % np.pi - np.pi / 2)
            if last_outcome == "empty" or angle < np.deg2rad(30):
                valid &= np.linalg.norm(points[:, :2] - last_point[:2], axis=1) > 3 * MOVE_TOLERANCE_M
        width = (left + right).mean(axis=1)
        # Prefer a narrow, symmetric section. Use proximity as a weaker cue
        # because the first landmark often lies in the middle of a wide surface.
        score = (0.6 * width + 0.35 * np.sqrt(distance[row, col])
                 + np.abs(left - right).mean(axis=1) + 4 * (1 - agreement))
        if valid.any():
            best = np.argmin(np.where(valid, score, np.inf))
            options.append((score[best], points[best], float(yaw)))
    if not options:
        return None
    _, center, yaw = min(options, key=lambda option: option[0])
    return center, yaw


def _grasp_and_lift(robot, arm, point, yaw, lift_m, measured, lift_on_close=False):
    descent = _move_down(robot, arm, point, closed=False, yaw=yaw)
    tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
    offset = tip - point
    measured["contact_point"] = tip.tolist()
    if not descent["ok"] and not (
        np.linalg.norm(offset[:2]) <= 2 * MOVE_TOLERANCE_M
        and 0 <= offset[2] <= CONTACT_CLEARANCE_M
    ):
        return "descent", f"descent stopped outside grasp range: {descent['why']}"
    if robot.remaining_steps <= GRIPPER_STEPS:
        return "blocked", "too few steps to close and lift"

    if lift_on_close:
        # Start unloading the object from the table while the jaws close.
        # Keep the measured horizontal wrist position and orientation fixed.
        wrist, orientation = robot.pose(arm)
        wrist = np.asarray(wrist).copy()
        robot.move_eef(arm, (wrist + [0, 0, CLOSING_RISE_M]).tolist(),
                       quaternion_wxyz=np.asarray(orientation).tolist(), gripper_closed=True)
        achieved_wrist, _ = robot.pose(arm)
        measured["rise_during_close_m"] = round(float(achieved_wrist[2] - wrist[2]), 4)
        if robot.remaining_steps <= GRIPPER_STEPS:
            return "blocked", "too few steps to settle the close and lift"

    grip = robot.set_gripper(arm, True)
    opening = robot.opening(arm)
    measured.update(opening_at_close=opening, opening=opening)
    if opening <= 0:
        return "empty", "the gripper closed without retaining contact"
    if not grip["ok"]:
        return "blocked", f"the gripper could not close: {grip['why']}"

    if not lift_on_close:
        tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
    # Wrist rise can exceed object rise when the object shifts between the pads.
    # Complete the requested lift first, then use a bounded reserve on a retained grasp.
    requested_rise = lift_m + MOVE_TOLERANCE_M
    for rise in (requested_rise, requested_rise + LIFT_RESERVE_M):
        lift = _move_down(robot, arm, tip + [0, 0, rise], closed=True, yaw=yaw)
        raised = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"]) - tip
        measured.update(gripper_rise_m=round(float(raised[2]), 4), opening=robot.opening(arm))
        if not lift["ok"]:
            return "blocked", f"the vertical lift was blocked: {lift['why']}"
        if measured["opening"] <= 0:
            return "slip", "the gripper lost contact during the lift"
        if robot.remaining_steps <= 0:
            break
    return None, raised


def pick_up(robot, target, lift_m=0.10):
    """Pick up a described object and lift it straight up by lift_m metres; pass the object description from the instruction."""
    if not isinstance(target, str) or not target.strip() or not camera_calibration._finite(lift_m) or lift_m <= 0:
        return {"ok": False, "measured": {}, "why": "describe the object and give a positive lift distance in metres"}
    if robot.remaining_steps <= GRIPPER_STEPS:
        return {"ok": False, "measured": {}, "why": "too few steps for pickup; use a fresh episode"}
    views = robot.images()
    if robot.vlm is None or not all(camera in views for camera in camera_calibration.CAMERAS):
        return {"ok": False, "measured": {}, "why": "enable vision with head and both wrist RGB views for arm selection"}

    initial = measure.locate(robot, target.strip())
    if not initial["ok"]:
        return initial
    coarse = np.asarray(initial["measured"]["point"])
    arm = initial["measured"]["nearest_arm"]
    wrist = f"cam_{arm}_wrist"
    measured = {"arm": arm, "initial_point": coarse.tolist()}

    def finish(ok, why):
        return {"ok": ok, "measured": measured, "why": why}

    grasp_yaw = 0.0
    landmark = f"a solid grasp point near the center of {target}, avoiding holes and thin edges"
    # A move can miss its goal and still leave a useful calibrated wrist view.
    for clearance, visual_target in ((HOVER_CLEARANCE_M, landmark),
                                     (HOVER_CLEARANCE_M - HOVER_ADJUSTMENT_M, target),
                                     (None, landmark)):
        if robot.remaining_steps <= GRIPPER_STEPS:
            return finish(False, "too few steps after localisation; use a fresh episode")
        if clearance is not None:
            hover = _move_down(robot, arm, coarse + [0, 0, clearance], closed=False)
            if not hover["ok"]:
                reason = hover["why"]
                continue
        if robot.opening(arm) < 0.5:
            opened = robot.set_gripper(arm, False)
            if not opened["ok"] or robot.opening(arm) < 0.5:
                return finish(False, "the gripper did not open at hover; clear it before trying again")
        fresh = _hover_measurement(robot, wrist, visual_target)
        if not fresh["ok"]:
            reason = fresh["why"]
            continue
        point = np.asarray(fresh["measured"]["point"])
        tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
        if np.linalg.norm(point - coarse) > HOVER_CLEARANCE_M or point[2] >= tip[2]:
            reason = "the new point is too far from the initial estimate or is above the gripper"
            continue
        # Keep the measured pose that registered the target before pinch alignment.
        view_position, view_orientation = (np.array(value, copy=True) for value in robot.pose(arm))
        measured.update(hover_point=point.tolist(), ray_gap_m=fresh["measured"]["ray_gap_m"])
        if clearance is not None:
            align_point = [*point[:2], tip[2]]
            if tip[2] - point[2] >= HOVER_ADJUSTMENT_M:
                grasp_yaw = _cross_body_yaw(robot, wrist, target, float(point[2]))
            aligned = _move_down(robot, arm, align_point, closed=False, yaw=grasp_yaw)
            if grasp_yaw and not aligned["ok"]:
                grasp_yaw = 0.0
                aligned = _move_down(robot, arm, align_point, closed=False)
            if not aligned["ok"]:
                reason = aligned["why"]
                continue
            if grasp_yaw:
                measured["grasp_yaw_deg"] = round(float(np.rad2deg(grasp_yaw)), 1)
        # From a partially reached hover, align during the open-gripper descent.
        break
    else:
        return finish(False, f"no reliable observation at hover: {reason}. Check that the target is visible and reachable before retrying.")

    attempts = measured["grasp_attempts"] = []
    tried = []
    refocused = False
    view_restored = False
    for trial in range(3):
        if robot.remaining_steps <= GRIPPER_STEPS:
            return finish(False, "too few steps to descend and lift")
        plan = _opposed_pinch(robot, wrist, point, tried)
        if plan is None and not refocused:
            refocused = True
            feature = (f"the midpoint across a narrow solid section of {target} with two opposed outer "
                       "edges and visible free space on both sides for gripper fingers. Look beyond the "
                       "center of the object. Avoid the middle of wide flat surfaces, tips and holes")
            focused = _hover_measurement(robot, wrist, feature, prefer_seed=True)
            if focused["ok"]:
                candidate = np.asarray(focused["measured"]["point"])
                tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
                if (np.linalg.norm(candidate - coarse) <= HOVER_CLEARANCE_M
                        and tip[2] - candidate[2] >= HOVER_ADJUSTMENT_M):
                    plan = _opposed_pinch(robot, wrist, candidate, tried)
                    if plan is not None:
                        fresh, point, visual_target = focused, candidate, feature
                        measured.update(hover_point=point.tolist(), ray_gap_m=fresh["measured"]["ray_gap_m"])
        if plan is None:
            reason = "head and wrist RGB did not agree on an opposed grasp"
            return finish(False, f"{detail}; {reason}" if tried else reason)
        center, yaw = plan
        # Choose the equivalent jaw orientation closest to the current wrist yaw.
        turn = (yaw - grasp_yaw + np.pi / 2) % np.pi - np.pi / 2
        tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
        grasp_point = center - [0, 0, PINCH_SEATING_M]
        if tip[2] - center[2] < HOVER_ADJUSTMENT_M:
            return finish(False, "the wrist is too close to the target to align both pads")
        if view_restored or abs(turn) > 1e-6 or np.linalg.norm(tip[:2] - center[:2]) > MOVE_TOLERANCE_M:
            aligned = _move_down(robot, arm, [*center[:2], tip[2]], closed=False, yaw=grasp_yaw + turn)
            if not aligned["ok"]:
                return finish(False, f"could not align the pads above the grasp: {aligned['why']}")
            grasp_yaw += turn

        attempt = {"grasp_yaw_deg": round(float(np.rad2deg(grasp_yaw)), 1)}
        outcome, detail = _grasp_and_lift(robot, arm, grasp_point, grasp_yaw, lift_m, attempt,
                                          lift_on_close=view_restored)
        attempts.append({**attempt, "outcome": outcome or "held"})
        last_point = np.asarray(attempt["contact_point"]) if outcome == "empty" else grasp_point
        tried.append((last_point, grasp_yaw, outcome))
        for key in ("rise_during_close_m", "opening_at_close", "opening", "gripper_rise_m"):
            measured.pop(key, None)
        measured.update(attempt)
        if outcome is None:
            raised = detail
            break
        if outcome == "blocked" or trial == 2 or robot.remaining_steps <= 2 * GRIPPER_STEPS:
            return finish(False, detail)

        # Retract above the measured pads before selecting a different cross-section.
        tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
        hover_height = max(tip[2], point[2] + HOVER_CLEARANCE_M)
        hover = _move_down(robot, arm, [*tip[:2], hover_height], closed=False, yaw=grasp_yaw)
        tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
        if tip[2] - point[2] < HOVER_ADJUSTMENT_M or robot.opening(arm) < 0.5:
            return finish(False, f"{detail}; could not reach an open recovery hover: {hover['why']}")
        view_restored = outcome == "empty"
        if view_restored:
            # A miss can put the target outside the view above the closing point.
            # Restore a viewpoint that saw it and register again in the new RGB.
            restored = robot.move_eef(arm, view_position.tolist(), quaternion_wxyz=view_orientation.tolist(),
                                      gripper_closed=False)
            if not restored["ok"]:
                return finish(False, f"{detail}; could not restore the observation pose: {restored['why']}")
            tip = np.asarray(robot_io.arm_state(robot, arm)["measured"]["position"])
        recovery = _hover_measurement(robot, wrist, visual_target)
        if not recovery["ok"]:
            return finish(False, f"{detail}; could not reobserve at hover: {recovery['why']}")
        updated = np.asarray(recovery["measured"]["point"])
        if np.linalg.norm(updated - coarse) > HOVER_CLEARANCE_M or tip[2] - updated[2] < HOVER_ADJUSTMENT_M:
            return finish(False, f"{detail}; the refreshed grasp point is outside recovery range")
        fresh, point = recovery, updated
        measured.update(hover_point=point.tolist(), ray_gap_m=fresh["measured"]["ray_gap_m"])

    after = robot_io._point_at(robot, "cam_high", visual_target)
    if not after["ok"]:
        return finish(False, "lift motion completed but the head view could not confirm the target moved; inspect before retrying")
    before_pixel = np.asarray(fresh["measured"]["head_pixel"])
    after_pixel = np.array([after["measured"]["u"], after["measured"]["v"]])
    start = camera_calibration._world_to_pixel(robot, "cam_high", *point)
    end = camera_calibration._world_to_pixel(robot, "cam_high", *(point + raised))
    if start["ok"] and end["ok"]:
        shift = np.array([end["measured"][axis] - start["measured"][axis] for axis in ("u", "v")])
        observed = after_pixel - before_pixel
        if np.linalg.norm(observed - shift) < np.linalg.norm(shift) / 2:
            return finish(True, "the gripper lifted while holding and the target followed in the head view")
    return finish(False, "lift motion completed but the head view did not confirm target movement; inspect before retrying")
