"""Where episodes actually run.

A backend runs one router model with one library snapshot on some tasks and returns one
EpisodeResult per episode. The learning loop never touches a simulator directly.
"""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess


@dataclass
class EpisodeResult:
    task: str
    layout: int
    success: bool
    score: float | None = None
    turns: int | None = None
    wall_s: float | None = None
    trace: str | None = None


class FakeBackend:
    """Deterministic stand-in for tests: `solves(task, workspace)` decides each episode."""

    def __init__(self, solves):
        self.solves = solves
        self.calls = []

    def run(self, tasks, corpus, episodes, workspace, output, first_layout=0):
        self.calls.append((tuple(tasks), corpus, episodes, str(workspace)))
        return [EpisodeResult(task, layout, bool(self.solves(task, Path(workspace))))
                for task in tasks for layout in range(first_layout, first_layout + episodes)]


class AmpBackend:
    """Runs `amp eval robodojo` (apple-aiml-research/ml-amp) with the library snapshot as the workspace.

    `model` is the AMP model key of the router endpoint. AMP itself needs Linux x86_64 with
    bubblewrap, Isaac Sim 5.1 and its RoboDojo pin (see README). The per-episode record fields
    read below (success, score, turns, wall_s) are UNVERIFIED against AMP's code: parsing fails
    closed when `success` is missing.
    """

    def __init__(self, amp_command, amp_cwd, model, harness="amp1_basic_rgb_only_nocal_rdrecipe_rdnotes",
                 prompt="amp1", reasoning=None, gpus="0", extra_args=()):
        self.amp_command = list(amp_command)
        self.amp_cwd = amp_cwd
        self.model = model
        self.harness = harness
        self.prompt = prompt
        self.reasoning = reasoning
        self.gpus = gpus
        self.extra_args = list(extra_args)

    def command(self, task, corpus, episodes, workspace, output, first_layout=0):
        cmd = [*self.amp_command, "eval", "robodojo", "--harness", self.harness, "--prompt", self.prompt,
               "--model", self.model, "--corpus", corpus, "--task", task, "--episodes", str(episodes),
               "--gpus", self.gpus, "--workspace", str(workspace), "--workspace-notebook", "2",
               "--workspace-max-bytes", "131072", "--output", str(output)]
        if first_layout:
            layouts = range(first_layout, first_layout + episodes)
            cmd += ["--layouts", ",".join(map(str, layouts))]
        if self.reasoning:
            cmd += ["--reasoning", self.reasoning]
        return cmd + self.extra_args

    def run(self, tasks, corpus, episodes, workspace, output, first_layout=0):
        results = []
        for task in tasks:
            task_output = Path(output) / task
            subprocess.run(self.command(task, corpus, episodes, workspace, task_output, first_layout),
                           cwd=self.amp_cwd, check=True)
            results += parse_amp_units(task_output, task)
        return results


def eval_seed_of(corpus):
    """robodojo-seedK -> RoboDojo published layout collection K."""
    prefix = "robodojo-seed"
    if not corpus.startswith(prefix) or not corpus[len(prefix):].isdigit():
        raise ValueError(f"Expected a corpus like robodojo-seed0, got {corpus}")
    return int(corpus[len(prefix):])


class NativeBackend:
    """Native Windows RoboDojo: one fresh simulator per episode, the router drives shared skills.

    `simulator`: python (Isaac Sim 5.1 venv), source (official RoboDojo checkout with Assets),
    bridge_source (GPT-as-Policy upstream bridge), graphics_api. `router`: either
    {"kind": "chat", "base_url", "model", "api_key_env"} or {"kind": "scripted", "calls": [...]}.
    """

    def __init__(self, simulator, router, max_calls=20, camera="cam_high", vision=None):
        self.simulator, self.router, self.max_calls, self.camera = dict(simulator), dict(router), max_calls, camera
        # VLM for perception skills; defaults to the router's own endpoint when the router is a chat model.
        if vision is None and self.router.get("kind") == "chat":
            vision = {k: v for k, v in self.router.items() if k in ("base_url", "model", "api_key_env", "extra_body")}
        self.vision = dict(vision) if vision else None

    def make_vision(self):
        import os
        from .native.program import VisionClient
        if not self.vision:
            return None
        spec = dict(self.vision)
        key_env = spec.pop("api_key_env", None)
        return VisionClient(api_key=os.environ.get(key_env) if key_env else None, **spec)

    def make_router(self):
        import os
        from .native.program import ChatRouter, ScriptedRouter
        spec = dict(self.router)
        kind = spec.pop("kind")
        if kind == "scripted":
            return ScriptedRouter(spec["calls"])
        if kind == "chat":
            key_env = spec.pop("api_key_env", None)
            return ChatRouter(api_key=os.environ.get(key_env) if key_env else None, **spec)
        raise ValueError(f"Unknown router kind: {kind}")

    def run_one(self, task, eval_seed, layout, workspace, output):
        from datetime import datetime, timezone
        import time
        from .library import version
        from .native.program import require_observation_protocol, run_episode
        from .native.robot import EpisodeEnded, Robot
        from .native.sim import Simulator
        observation_protocol = require_observation_protocol(workspace)
        output = Path(output)
        if (output / "native").exists() or (output / "experiment_metadata.json").exists():
            raise FileExistsError(f"Episode directory already contains a native run: {output}")
        metadata = {"observation_protocol": observation_protocol, "task": task, "eval_seed": eval_seed, "layout": layout, "library_version": version(workspace),
                    "started_utc": datetime.now(timezone.utc).isoformat(), "router_kind": self.router["kind"],
                    "router_model": self.router.get("model"), "router_max_decisions": self.max_calls,
                    "vision_enabled": self.vision is not None,
                    "router_temperature": self.router.get("temperature"), "camera": self.camera,
                    "graphics_api": self.simulator.get("graphics_api"), "phase_seconds": {}}
        clock = time.monotonic()
        phase = "simulator_start"
        phase_start = clock
        router = vision = None
        try:
            with Simulator(task=task, eval_seed=eval_seed, output=output, **self.simulator) as sim:
                now = time.monotonic()
                metadata["phase_seconds"][phase] = now - phase_start
                phase, phase_start = "reset", now
                try:
                    reset = sim.reset(layout)
                except Exception:
                    now = time.monotonic()
                    metadata["failed_phase"] = phase
                    metadata["phase_seconds"][phase] = now - phase_start
                    phase, phase_start = "shutdown", now
                    raise
                metadata["episode_id"] = reset["episode_id"]
                now = time.monotonic()
                metadata["phase_seconds"][phase] = now - phase_start
                phase, phase_start = "policy", now
                vision = self.make_vision()
                robot = Robot(sim.rpc, reset["episode_id"], vlm=vision)
                router = self.make_router()
                try:
                    summary = run_episode(robot, workspace, task, router, output / "router.jsonl",
                                          self.max_calls, self.camera)
                    if not robot.ended:
                        # The router has stopped, but the benchmark judges the scene up to its deadline; an
                        # episode closed early is recorded as incomplete and counts for nothing. Stand still.
                        try:
                            robot.hold(robot.remaining_steps)
                        except EpisodeEnded:
                            pass
                        summary.update(steps=robot.step_id, success=robot.success, held_to_deadline=True)
                    if not robot.ended:
                        sim.finish("router_stopped", robot.step_id)
                except Exception:
                    metadata["failed_phase"] = phase
                    raise
                finally:
                    now = time.monotonic()
                    metadata["phase_seconds"][phase] = now - phase_start
                    phase, phase_start = "shutdown", now
        except Exception as error:
            metadata["error_type"] = type(error).__name__
            metadata.setdefault("failed_phase", phase)
            raise
        finally:
            metadata["phase_seconds"][phase] = time.monotonic() - phase_start
            metadata["elapsed_s"] = time.monotonic() - clock
            metadata["ended_utc"] = datetime.now(timezone.utc).isoformat()
            metadata["router_http"] = router.request_stats() if hasattr(router, "request_stats") else None
            metadata["vision_http"] = vision.chat.request_stats() if vision is not None else None
            if output.is_dir():
                temp = output / "experiment_metadata.tmp"
                temp.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
                temp.replace(output / "experiment_metadata.json")
        outcome = sim.outcome()
        if outcome is None:
            raise RuntimeError(f"INSUFFICIENT_DATA: no evaluation_outcome.json under {output}")
        record = dict(summary, native=outcome, wall_s=time.monotonic() - clock)
        (Path(output) / "episode.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        success = bool(outcome.get("valid_for_success_rate") and outcome.get("native_success"))
        return EpisodeResult(task, layout, success, outcome.get("native_score"), summary["calls"],
                             record["wall_s"], str(output))

    @staticmethod
    def finished(task, layout, output):
        """The result of an episode that an interrupted batch already completed in `output`, or None."""
        for folder in (Path(output) / task, Path(output) / "reset_retry" / task):
            record = folder / f"{layout:04d}" / "episode.json"   # written last, so it marks a complete episode
            if record.is_file():
                data = json.loads(record.read_text(encoding="utf-8"))
                native = data["native"]
                success = bool(native.get("valid_for_success_rate") and native.get("native_success"))
                return EpisodeResult(task, layout, success, native.get("native_score"), data["calls"],
                                     data["wall_s"], str(record.parent))
        return None

    def run(self, tasks, corpus, episodes, workspace, output, first_layout=0):
        eval_seed = eval_seed_of(corpus)
        import time
        from .native.experiment_metadata import export
        results, invalid = [], []
        for task in tasks:
            for layout in range(first_layout, first_layout + episodes):
                # Two failures happen before the policy has acted, so a fresh simulator tries once more:
                # RoboDojo cannot settle some cluttered layouts at reset ("UnStableError"), and the simulator
                # sometimes hangs while starting. A layout that fails twice this way has no episode: it is
                # written to invalid_layouts.json and left out of the results, never counted as a failure.
                done = self.finished(task, layout, output)
                if done:
                    results.append(done)
                    continue
                for attempt, folder in enumerate((Path(output) / task, Path(output) / "reset_retry" / task), 1):
                    episode = folder / f"{layout:04d}"
                    if episode.exists():   # left unfinished by an interrupted batch: keep it, out of the way
                        episode.rename(episode.with_name(f"{episode.name}.interrupted_{int(time.time())}"))
                    try:
                        results.append(self.run_one(task, eval_seed, layout, workspace, episode))
                        break
                    except (RuntimeError, TimeoutError) as error:
                        unstable = "UnStableError" in str(error)
                        if not unstable and not isinstance(error, TimeoutError):
                            raise
                        if attempt == 2:
                            reason = "scene unstable at reset twice" if unstable else "simulator did not start twice"
                            invalid.append({"task": task, "layout": layout, "reason": reason})
            if not any(result.task == task for result in results):
                raise RuntimeError(f"INSUFFICIENT_DATA: no layout of {task} could be reset under {output}")
        if invalid:
            Path(output).mkdir(parents=True, exist_ok=True)
            (Path(output) / "invalid_layouts.json").write_text(json.dumps(invalid, indent=2), encoding="utf-8")
        if results:
            export(Path(output), Path(output) / "metadata")
        return results


def parse_amp_units(output, task):
    units = sorted(Path(output).glob(f"*/agentic/units/{task}__*.json"))
    if not units:
        raise RuntimeError(f"INSUFFICIENT_DATA: no AMP episode records for {task} under {output}")
    results = []
    for path in units:
        record = json.loads(path.read_text(encoding="utf-8"))
        if "success" not in record:
            raise RuntimeError(f"INSUFFICIENT_DATA: {path} has no success field")
        layout = int(path.stem.rsplit("__", 1)[1])
        results.append(EpisodeResult(task, layout, bool(record["success"]), record.get("score"),
                                     record.get("turns"), record.get("wall_s"), str(path.parent.parent / "episodes")))
    return results


def success_by_task(results):
    table = {}
    for result in results:
        wins, total = table.get(result.task, (0, 0))
        table[result.task] = (wins + result.success, total + 1)
    return table
