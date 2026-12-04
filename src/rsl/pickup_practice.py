"""Sol revises pickup skills from Qwen practice rollouts and RGB observations."""
from copy import copy
import json
import math
from pathlib import Path
import re
import numpy as np
import yaml

from .native.images import png_bytes
from .native.robot import CAMERAS

from .library import check, snapshot, version
from .reviewers import CommandReviewer


TASK = "general_pickup"


class FixedPickup:
    """Call the public pickup skill once, using only the task instruction."""

    def __init__(self):
        self.called = False

    def decide(self, system, turn, image_png):
        if self.called:
            return {"tool": "done", "args": {"answer": "Fixed pickup attempt finished"}}
        instruction = turn.splitlines()[0]
        match = re.fullmatch(r"Task: Pick up (.+?) by (\d+(?:\.\d+)?) cm\.?", instruction, re.I)
        if not match:
            raise ValueError(f"Unrecognized pickup instruction: {instruction}")
        self.called = True
        return {"tool": "manipulate.pick_up", "args": {"target": match[1], "lift_m": float(match[2]) / 100}}


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def episode(backend, library, output, layout):
    rows = backend.run([TASK], "robodojo-seed0", 1, library, output, first_layout=layout)
    if len(rows) != 1 or (rows[0].task, rows[0].layout) != (TASK, layout):
        raise RuntimeError(f"Missing scheduled case {layout} at {output}")
    result = read_episode(Path(rows[0].trace), layout)
    print(f"{output}: success={result['success']} score={result['score']}", flush=True)
    return result


def read_episode(trace, layout):
    record = json.loads((trace / "episode.json").read_text(encoding="utf-8"))
    native = record["native"]
    if (native.get("complete") is not True or native.get("valid_for_success_rate") is not True
            or type(native.get("native_success")) is not bool
            or type(native.get("native_score")) not in (int, float) or not math.isfinite(native["native_score"])):
        raise RuntimeError(f"Incomplete official score at {trace}")
    result = dict(layout=layout, success=native["native_success"], score=native["native_score"],
                  policy_outcome=record["outcome"], steps=record["steps"], trace=str(trace.resolve()),
                  instruction=record["instruction"], image_steps=record["review_image_steps"])
    return result


def practice(backend, library, folder, layouts, repeats):
    rows = [episode(backend, library, folder / f"repeat_{i}/layout_{layout}", layout)
            for i in range(repeats) for layout in layouts]
    save(folder / "results.json", rows)
    return rows


class PracticeViews:
    """Rows are successive steps, columns are head, left wrist and right wrist."""

    def __init__(self):
        self.samples = {}
        self.last = None

    def __call__(self, step, observation):
        self.last = step, observation
        if step % 40 == 0:
            self.samples[step] = self.row(observation)

    @staticmethod
    def row(observation):
        return np.concatenate([observation[name][::2, ::2] for name in CAMERAS], axis=1)

    def write(self, path):
        step, observation = self.last
        self.samples[step] = self.row(observation)
        path.write_bytes(png_bytes(np.concatenate(list(self.samples.values()), axis=0)))
        return list(self.samples)


def feedback(groups):
    lines, images = [], []
    for mode, rows in groups:
        for row in rows:
            trace = Path(row["trace"])
            images.append(trace / "practice_rgb.png")
            lines.append(f"Image {len(images)}: {mode}, layout {row['layout']}, {row['instruction']}. "
                         f"Rows show steps {row['image_steps']}; columns: head, left wrist, right wrist. "
                         f"Official success={row['success']}, score={row['score']}, end={row['policy_outcome']}.")
            for line in (trace / "router.jsonl").read_text(encoding="utf-8").splitlines():
                event = json.loads(line)
                lines.append(json.dumps({k: event.get(k) for k in ("call", "result", "step")})[:3000])
    return "\n".join(lines), images


def reuse_seed(snapshot_path, config, library, layouts):
    original = yaml.safe_load(Path(snapshot_path).read_text(encoding="utf-8"))
    folder = Path(original["run_dir"])
    if (original["backend"] != config["backend"] or original["split"] != config["split"]
            or original["pickup_practice"]["practice_layouts"] != layouts
            or version(folder / "seed") != version(library)):
        raise ValueError("Seed run configuration or library mismatch")
    saved = json.loads((folder / "seed_qwen/results.json").read_text(encoding="utf-8"))
    if [row["layout"] for row in saved] != layouts:
        raise ValueError("Incomplete or mismatched seed practice panel")
    for row in saved:
        trace = Path(row["trace"]).resolve()
        meta = json.loads((trace / "experiment_metadata.json").read_text(encoding="utf-8"))
        if (not trace.is_relative_to((folder / "seed_qwen").resolve())
                or (meta["task"], meta["layout"], meta["eval_seed"], meta["library_version"])
                != (TASK, row["layout"], 0, version(library))
                or read_episode(trace, row["layout"]) != row or not (trace / "practice_rgb.png").is_file()):
            raise ValueError(f"Seed practice provenance mismatch at {trace}")
    return saved


def learn_pickup(config, split, backend, seed_run_config=None):
    settings = config["pickup_practice"]
    layouts = settings["practice_layouts"]
    if (TASK not in split.train or split.corpora["learn"] != "robodojo-seed0"
            or sorted(layouts) != list(range(split.episodes["learn"])) or settings["revisions"] < 1
            or [r["name"] for r in config["reviewers"]] != ["sol"]
            or not backend.hold_to_deadline or not backend.record_practice_views
            or backend.router["kind"] != "chat" or not backend.vision):
        raise ValueError("Expected all pickup practice layouts, Qwen vision and one Sol reviewer")
    run = Path(config["run_dir"])
    run.mkdir(parents=True, exist_ok=False)
    current = snapshot(config["seed_library"], run / "seed", [TASK])
    problems = check(current, [TASK], split.held_out)
    if problems:
        raise ValueError(problems)
    fixed = copy(backend)
    fixed.router = {"kind": "fixed_pickup"}
    reviewer = CommandReviewer(**config["reviewers"][0])
    instructions = ("Study the practice RGB images alongside Qwen's calls, failures and native scores. "
                    "Write or revise manipulate.pick_up(robot, target, lift_m=0.10). Keep this public "
                    "skill available by that name both with and without the practice task profile. "
                    "Remeasure the target at hover using the head and active wrist before descent. "
                    "Use the corrected point and handle missing observations. Make the skill usable by Qwen "
                    "on a described object. Every valid revision runs with Qwen on all practice layouts. "
                    "An independent fixed invocation helps distinguish skill failures from routing errors.")
    if seed_run_config:
        rows = reuse_seed(seed_run_config, config, current, layouts)
        save(run / "seed_feedback_source.json", {"config": str(seed_run_config), "episodes": rows})
    else:
        rows = practice(backend, current, run / "seed_qwen", layouts, 1)
    groups = [("seed Qwen", rows)]
    history = [{"stage": "seed", "version": version(current), "qwen_wins": sum(r["success"] for r in rows),
                "qwen_attempts": len(rows)}]
    retry_note = ""
    save(run / "learning_curve.json", history)
    for index in range(settings["revisions"]):
        folder = run / f"revision_{index + 1}"
        candidate = snapshot(current, folder / "library", [TASK])
        observations, images = feedback(groups)
        packet = "\n\n".join([instructions, retry_note, observations])
        (folder / "practice_feedback.txt").write_text(packet, encoding="utf-8")
        if reviewer.propose(candidate, packet, [TASK], images=images):
            raise RuntimeError(f"Sol reviewer failed; see {folder / 'sol.log'}")
        problems = check(candidate, [TASK], split.held_out)
        if not problems:
            from .native.program import load_skills, tool_table
            skills = load_skills(candidate)
            if tool_table(candidate, TASK, skills)[1].get("manipulate.pick_up") != "manipulate.pick_up":
                problems.append("Expose manipulate.pick_up under its public name")
        if problems or version(candidate) == version(current):
            retry_note = f"Repair the proposal: {problems or ['no edits']}"
            history.append({"stage": index + 1, "unscored": retry_note})
            save(run / "learning_curve.json", history)
            continue
        current = candidate
        retry_note = ""
        routed = practice(backend, current, folder / "qwen", layouts, 1)
        # Probe two practice scenes, preferring Qwen failures, after Qwen has already acted.
        probes = [r["layout"] for r in sorted(routed, key=lambda r: r["success"])[:2]]
        diagnostics = practice(fixed, current, folder / "fixed", probes, 1)
        groups = [("Qwen", routed), ("fixed call", diagnostics)]
        wins = sum(r["success"] for r in routed)
        history.append({"stage": index + 1, "version": version(current), "qwen_wins": wins,
                        "qwen_attempts": len(routed), "fixed_wins": sum(r["success"] for r in diagnostics),
                        "fixed_layouts": probes})
        save(run / "learning_curve.json", history)
        if wins == len(layouts):
            break
    if current == run / "seed":
        raise RuntimeError("Sol produced no runnable revision")
    frozen = snapshot(current, run / "library", [TASK])
    repeat = practice(backend, frozen, run / "repeat_qwen", layouts, 1)
    save(run / "practice_summary.json", {"library_version": version(frozen), "history": history,
         "repeat_qwen_wins": sum(r["success"] for r in repeat), "repeat_attempts": len(repeat),
         "repeated_success_layouts": [a["layout"] for a, b in zip(routed, repeat) if a["success"] and b["success"]]})


