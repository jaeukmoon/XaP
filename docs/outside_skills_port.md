# Pre-provided skills rewritten for camera-only sensing

`seeds/provided-skills` starts from two outside sources. Their code was not copied: every skill here is a
rewrite on this library's sensing (vision-model pointing, two-view measurement, measured arm state), because
the originals need SAM3 masks, depth or point clouds, oriented boxes and a collision-aware planner, which the
observation protocol and the home machine exclude. The step order and the checks follow the originals.

- open-robot-skills (GaP), github.com/graph-robots/open-robot-skills at 752dfbd, Apache-2.0. The public
  repository has 33 skill folders (82 scripts); the paper states 51.
- PyRUA-Lean, github.com/DAGroup-PKU/PyRUA-Lean at 3cb319e, Apache-2.0. Only its general RoboDojo tools
  (`src/pyrualean/hosts/robodojo_tools.py`) were used. Its 54 per-task programs are solutions to single
  tasks, test tasks included, and were neither read nor used.

## What the router sees (11 tools)

- `measure.locate(target)`
- `manipulate.pick_up(target, lift_m, yaw_deg)`, `manipulate.place_on(destination)`,
  `manipulate.put_in(container)`, `manipulate.home(arm)`
- `check.holding(arm)`, `check.placed(target, destination)`
- `robot_io.arm_state`, `robot_io.move_arm`, `robot_io.set_gripper`, `robot_io.inspect_view`

## GaP skills rewritten (14 of 33)

- perceiving-objects, perceiving-objects-oneshot -> `measure.locate`. Detection, mask and depth cloud are
  replaced by a pointed pixel in the head camera and one in a wrist camera, intersected.
- perceiving-object-parts, perceiving-functional-features -> `measure.locate` with the part described in
  words ("the handle of the pan"). A point only: no fitted axis, radius or typed feature.
- proposing-short-axis-grasps, grasping-short-axis -> `manipulate._closing_yaw`. The long side comes from
  the two ends the vision model points at, instead of an oriented box.
- grasping-direct-ik, grasping-with-planner -> `manipulate.pick_up`: turn above the thing, then come
  straight down. No planner fallback.
- selecting-reachable-grasp -> inside `pick_up`: when the turned pose cannot be reached, the unturned one
  is tried; the move result decides, there is no separate inverse-kinematics query.
- verifying-grasps -> inside `pick_up` (stopped where it was sent before closing; jaws not at their stop;
  still not at their stop after the lift) and `check.holding`. The "object visible near the hand" check is
  not done.
- planning-held-object-motion, executing-held-object-motion -> `manipulate._carry_and_release`: up first,
  across at carry height, then down. No collision world.
- transporting-objects -> `manipulate.place_on` (surface) and `manipulate.put_in` (walled container:
  release above the rim).
- verifying-placement -> `check.placed`, a yes/no question to the vision model instead of a depth test.

## PyRUA-Lean general tools

- `move_pose`, `grip` -> `robot_io.move_arm`, `robot_io.set_gripper` (already in the seed).
- `home` -> `manipulate.home`.
- `locate`, `back_project`, `probe` -> `measure.locate` and the hidden `camera_calibration` blocks.
- `object_geometry` (extent, heading and top from a mask and depth) -> not ported; needs depth.

## GaP skills not rewritten (19 of 33), and why

- Need a point cloud or depth by construction: grasping-concave-contour, grasping-linear-feature (3-D
  axis with inclination), reconstructing-collision-worlds, registering-held-objects, proposing-side-grasps
  (box swept at twelve azimuths).
- Need a tracker or repeated segmentation: tracking-objects, perceiving-next-item,
  perceiving-relational-correspondences, perceiving-sorting-pairs. The router can ask
  `robot_io.inspect_view` and call `measure.locate` instead; no dedicated tool exists yet.
- Precise mating of features: computing-feature-mating-poses, executing-feature-mating,
  placing-held-feature. They need feature frames at millimetre accuracy.
- Cable routing: anchoring-a-free-end, perceiving-deformable-linear-objects, perceiving-routing-fixtures,
  plugging-a-cable-end, seating-a-cable-crossing, verifying-a-cable-route.
- tipping-over-a-surface-edge: a contact-rich motion that depends on a measured box.

## Not in either source

- Handing a thing from one gripper to the other. No general handover skill exists in GaP or in PyRUA-Lean's
  general tools. It has to be learned from train tasks.
