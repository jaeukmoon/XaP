"""The robot API that skills use, in the style of RAX's program context.

Every control step: the bridge solves one bounded IK update for both end-effector targets
(link6 pose in the world frame), then executes that 14-D joint action for one 25 Hz step.
Arms: index 0 = left, 1 = right. Gripper opening: 0 closed, 1 open.
"""
import numpy as np

from .images import png_bytes

ARMS = {"left": 0, "right": 1}
OPENING = {"left": 6, "right": 13}
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class EpisodeEnded(Exception):
    """The native episode terminated (success or failure) or hit its step limit."""


class Robot:
    def __init__(self, rpc, episode_id, step_id=0, vlm=None):
        self._rpc, self.episode_id, self.step_id = rpc, episode_id, step_id
        self.vlm = vlm  # optional callable(prompt, png_bytes) -> text, for perception skills
        self.ended = self.success = False
        self._commanded = {}  # arm -> True (closed) or False (open), once a skill has commanded its gripper
        self.obs = self._observe()

    def _request(self, op, **kwargs):
        return self._rpc.request(op, episode_id=self.episode_id, step_id=self.step_id, **kwargs)

    def _observe(self):
        raw = self._request("teacher_observation")
        obs = {k: raw[k] for k in ("instruction", "remaining_steps", "states", "eef_positions", "eef_quaternions_wxyz")}
        for name in CAMERAS:
            if name in raw:
                rgb = np.asarray(raw[name])
                if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] not in (3, 4):
                    raise ValueError(f"{name} must be an RGB camera frame")
                obs[name] = rgb[:, :, :3].copy()
        return obs

    # ---- reading -------------------------------------------------------------------------
    @property
    def instruction(self):
        return self.obs["instruction"]

    @property
    def remaining_steps(self):
        return int(self.obs["remaining_steps"])

    def images(self):
        return {name: self.obs[name] for name in CAMERAS if name in self.obs}

    def png(self, camera="cam_high"):
        return png_bytes(self.obs[camera])

    def pose(self, arm):
        i = ARMS[arm]
        return (np.asarray(self.obs["eef_positions"], float)[i].copy(),
                np.asarray(self.obs["eef_quaternions_wxyz"], float)[i].copy())

    def opening(self, arm):
        return float(np.asarray(self.obs["states"], float)[OPENING[arm]])

    # ---- acting --------------------------------------------------------------------------
    def _targets(self, overrides):
        targets = {}
        for arm in ARMS:
            position, quaternion = self.pose(arm)
            opening = self.opening(arm)
            # A gripper keeps the last command it was given. Commanding the measured opening instead would
            # stop squeezing a held object as soon as that arm is not the one being moved.
            closed = self._commanded.get(arm)
            if closed is None:
                closed, opening = bool(opening < 0.5), opening
            else:
                opening = 0.0 if closed else 1.0
            target = dict(position=position.tolist(), quaternion_wxyz=quaternion.tolist(),
                          gripper_closed=closed, gripper_opening=opening)
            override = overrides.get(arm, {})
            if "gripper_closed" in override:
                self._commanded[arm] = bool(override["gripper_closed"])
            target.update(override)
            targets[arm] = target
        return targets

    def step(self, overrides):
        """One IK update toward the targets plus one physics step. Raises EpisodeEnded at the end."""
        if self.ended:
            raise EpisodeEnded("episode already ended")
        ik = self._request("eef_joint_target", targets=self._targets(overrides))
        ack = self._request("chunk_step", actions=np.asarray([ik["action"]], np.float32))
        row = ack["steps"][-1]
        self.step_id = int(ack["step_id"])
        self.success = bool(row["success"])
        self.ended = bool(row["terminated"] or row["truncated"])
        if not self.ended:
            self.obs = self._observe()
        else:
            raise EpisodeEnded("success" if self.success else "ended without success")
        return {k: row[k] for k in ("success", "terminated", "truncated")}

    def move_eef(self, arm, position, quaternion_wxyz=None, gripper_closed=None, tolerance_m=0.005,
                 tolerance_rad=0.05, max_steps=80, stall_steps=8):
        """Drive one end-effector to a world-frame position (and optional orientation); the other arm holds.
        Stops early when neither position nor orientation error improved over `stall_steps` steps."""
        goal = np.asarray(position, float)
        if goal.shape != (3,) or not np.isfinite(goal).all():
            return refuse("position must be three finite numbers in metres (world frame)")
        goal_q = None
        if quaternion_wxyz is not None:
            goal_q = np.asarray(quaternion_wxyz, float)
            if goal_q.shape != (4,) or not np.isfinite(goal_q).all() or abs(np.linalg.norm(goal_q) - 1) > 1e-3:
                return refuse("quaternion_wxyz must be a unit quaternion [w, x, y, z]")
        override = {"position": goal.tolist()}
        if goal_q is not None:
            override["quaternion_wxyz"] = goal_q.tolist()
        if gripper_closed is not None:
            override.update(gripper_closed=bool(gripper_closed), gripper_opening=0.0 if gripper_closed else 1.0)

        def errors():
            position_now, q_now = self.pose(arm)
            angle = 0.0 if goal_q is None else angle_between(q_now, goal_q)
            return float(np.linalg.norm(position_now - goal)), angle

        start, history = self.step_id, []
        for _ in range(max_steps):
            error, angle = errors()
            if error <= tolerance_m and angle <= tolerance_rad:
                break
            history.append((error, angle))
            if len(history) > stall_steps:
                old_error, old_angle = history[-stall_steps - 1]
                if old_error - error < 0.001 and old_angle - angle < 0.01:
                    break
            self.step({arm: override})
        error, angle = errors()
        measured = dict(error_m=round(error, 4), angle_rad=round(angle, 3), steps=self.step_id - start,
                        position=self.pose(arm)[0].round(4).tolist())
        if error > tolerance_m or angle > tolerance_rad:
            return result(False, f"{arm} end-effector stopped {error:.3f} m and {angle:.2f} rad from the target; it "
                                 "is unreachable or blocked. Choose a closer or higher target; do not repeat this call.",
                          measured)
        return result(True, "reached", measured)

    def set_gripper(self, arm, closed, steps=15):
        start = self.step_id
        opening = 0.0 if closed else 1.0
        for _ in range(steps):
            self.step({arm: dict(gripper_closed=bool(closed), gripper_opening=opening)})
        return result(True, "gripper command held", dict(opening=round(self.opening(arm), 3), steps=self.step_id - start))

    def hold(self, steps):
        for _ in range(steps):
            self.step({})


def angle_between(q1, q2):
    """Rotation angle between two wxyz quaternions, in radians."""
    dot = abs(float(np.dot(np.asarray(q1, float), np.asarray(q2, float))))
    return 2.0 * float(np.arccos(min(1.0, dot)))


def result(ok, why, measured):
    return {"ok": bool(ok), "measured": measured, "why": why}


def refuse(why, **measured):
    return result(False, why, measured)
