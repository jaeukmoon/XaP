# Observation protocol

Use AMP1's RoboDojo visual input condition: head and wrist RGB plus measured joint, gripper and end-effector state. Never provide depth, ground-truth masks, scene geometry, or camera intrinsics or extrinsics from configuration, simulation, or older libraries. Geometry and calibration may be estimated from allowed observations. Use identical inputs and tools before and after learning.
