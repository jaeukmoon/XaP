"""Predeclared pickup readiness experiment. Only Sol edits the candidate libraries."""
import argparse
from contextlib import contextmanager
from copy import copy
import hashlib
import json
import os
from pathlib import Path
import shutil

import yaml

from .cli import _backend
from .library import changed_files, check, snapshot, version
from .pickup_practice import TASK, feedback, read_episode
from .reviewers import CommandReviewer
from .splits import load_split


class SkillReviewer(CommandReviewer):
    template = """You are Sol, the sole author of the Python robot skills for Qwen.
Edit only skills/*.py in this workspace. The controller owns all prompts, profiles, schedules,
tests and evaluation. Use the supplied training evidence and current library only; never inspect
other runs, task implementations, layouts, scores from other panels, or historical memory.
Use public robot methods, measured state, head/wrist RGB and fixed camera calibration.
Exclude simulator object poses, depth, masks, evaluator state and per-scene geometry.
Expose at most {max_tools} public tools with concise docstrings and the existing ok/measured/why
contract. Put any test fixtures outside the library. Explain the single principal change and
its evidence in your final message. Practice tasks: {train}.

{packet}
"""


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


@contextmanager
def run_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def panel_score(rows, layouts):
    if (len(rows) != 2 or any([r["layout"] for r in rep] != list(layouts) for rep in rows)
            or any(type(r["success"]) is not bool for rep in rows for r in rep)):
        raise ValueError("Expected two complete ordered repeats")
    wins = [sum(r["success"] for r in rep) for rep in rows]
    same = sum(a["success"] and b["success"] for a, b in zip(*rows))
    return min(wins), same, sum(wins)


def verified_row(trace, task, layout, lib_hash, kind):
    meta = read(trace / "experiment_metadata.json")
    if (meta["task"], meta["layout"], meta["eval_seed"], meta["library_version"], meta["router_kind"]) != (
            task, layout, 0, lib_hash, kind):
        raise ValueError(f"Episode identity mismatch at {trace}")
    row = read_episode(trace, layout)
    official = read(trace / "native/evaluation_outcome.json")
    if (official != read(trace / "episode.json")["native"] or not meta["episode_id"]
            or not (trace / "practice_rgb.png").is_file() or not (trace / "router.jsonl").is_file()):
        raise ValueError(f"Missing or inconsistent episode evidence at {trace}")
    return dict(row, task=task, episode_id=meta["episode_id"])


def run_case(backend, library, out, task, layout):
    lib_hash = version(library)
    kind = backend.router["kind"]
    out.mkdir(parents=True, exist_ok=True)
    # Resume after a completed simulator process even if the controller was interrupted before logging.
    traces = list(out.glob(f"attempt_*/*/{layout:04d}/episode.json"))
    traces += list(out.glob(f"attempt_*/reset_retry/*/{layout:04d}/episode.json"))
    if len(traces) > 1:
        raise ValueError(f"Duplicate scored case at {out}")
    if traces:
        return verified_row(traces[0].parent, task, layout, lib_hash, kind)
    if shutil.disk_usage(out).free < 3 * 1024**3:
        raise RuntimeError(f"Insufficient recording space under {out}")
    attempt = out / f"attempt_{len(list(out.glob('attempt_*'))) + 1}"
    rows = backend.run([task], "robodojo-seed0", 1, library, attempt, first_layout=layout)
    if len(rows) != 1:
        raise ValueError(f"Missing scheduled episode: {out}")
    row = verified_row(Path(rows[0].trace), task, layout, lib_hash, kind)
    print(f"{out}: official_success={int(row['success'])} score={row['score']}", flush=True)
    return row


def practice_panels(backend, library, folder, layouts):
    panels = [[run_case(backend, library, folder / f"repeat_{i}/layout_{layout}", TASK, layout)
               for layout in layouts] for i in range(2)]
    if len({r["episode_id"] for rep in panels for r in rep}) != 2 * len(layouts):
        raise ValueError("Duplicate episode across practice repeats")
    write(folder / "panels.json", panels)
    return panels


def freeze(source, target, tasks):
    if target.exists():
        if version(target) != version(source):
            raise ValueError(f"Snapshot differs from source at {target}")
        return target
    return snapshot(source, target, tasks)


def author(reviewer, parent, folder, seen, blocked, packet, images):
    receipt = folder / "review.json"
    candidate = folder / "library"
    if receipt.exists():
        saved = read(receipt)
        if saved["parent"] != version(parent) or saved["candidate"] != version(candidate):
            raise ValueError(f"Review provenance mismatch in {folder}")
        return candidate, saved["problems"]
    if candidate.exists():
        candidate.rename(folder / f"interrupted_library_{len(list(folder.glob('interrupted_library_*'))) + 1}")
    snapshot(parent, candidate, seen)
    (folder / "practice_feedback.txt").write_text(packet, encoding="utf-8")
    if reviewer.propose(candidate, packet, seen, images=images):
        raise RuntimeError(f"Reviewer process failed in {folder}")
    for backup in (candidate / "skills").glob("*.bak"):
        archive = folder / "review_backups"
        archive.mkdir(exist_ok=True)
        backup.rename(archive / backup.name)
    problems = check(candidate, seen, blocked)
    changes = changed_files(parent, candidate)
    if any(Path(p).parent.as_posix() != "skills" or not p.endswith(".py") for p in changes):
        problems.append("Sol may modify only top-level Python skill files")
    if version(candidate) == version(parent):
        problems.append("No library changes")
    write(receipt, {"parent": version(parent), "candidate": version(candidate), "problems": problems})
    return candidate, problems


def readiness(config, runtime, root):
    split = load_split(runtime["split"])
    layouts = config["practice_layouts"]
    holdout = config["confirmation_layouts"]
    if (layouts != list(range(split.episodes["learn"])) or len(set(holdout)) != 5 or min(holdout) < 15
            or len(runtime["reviewers"]) != 1 or "gpt-6.2-sol" not in runtime["reviewers"][0]["command"]):
        raise ValueError("Invalid Sol reviewer or pickup panels")
    backend = _backend(runtime)
    fixed = copy(backend)
    fixed.router = {"kind": "fixed_pickup"}
    reviewer = SkillReviewer(**runtime["reviewers"][0])
    start, seed = Path(config["starting_library"]), Path(runtime["seed_library"])
    if (version(start), version(seed)) != (config["starting_version"], config["seed_version"]):
        raise ValueError("Starting libraries differ from the predeclared versions")
    current = freeze(start, root / "initial/library", [TASK])
    current_rows = practice_panels(backend, current, root / "initial", layouts)
    best = panel_score(current_rows, layouts)
    history = [{"stage": "initial", "rank": best, "version": version(current)}]
    issues = ""
    for i in range(config["max_new_sol_revisions"]):
        if best[0] >= config["practice_wins_each"] and best[1] >= config["repeated_wins"]:
            break
        stage = root / f"sol_revision_{i+1}"
        failed = sorted(layouts, key=lambda j: (sum(rep[j]["success"] for rep in current_rows), j))
        probes = [run_case(fixed, current, stage / f"fixed_before_edit/layout_{j}", TASK, j) for j in failed[:2]]
        # Keep examples of successful approaches as well as failures. Both repeats are identified.
        compact = [next((r for r in rep if r["success"]), rep[0]) for rep in current_rows]
        packet, images = feedback([("Qwen practice repeat 1", current_rows[0]),
                                   ("Qwen repeat 2 example", compact[1:]), ("fixed single call", probes)])
        counts = [[r["success"] for r in rep] for rep in current_rows]
        directions = ("Improve Qwen pickup using this measured incumbent as the starting point. Preserve its "
                      "working grasps. Make one causal change based on the primary failed action. Compare the "
                      "RGB and the measurements of successful and failed scenes. Retain the public skill "
                      "manipulate.pick_up(target, lift_m), and use available RGB observations for pre-grasp "
                      "refinement. Avoid adding refusal conditions unless the supplied outcomes justify them. "
                      "Edit only your library; run any local unit fixtures outside it. "
                      f"Official successes, layout order {layouts}, repeats: {counts}. {issues}\n")
        cand, problems = author(reviewer, current, stage, [TASK], split.held_out, directions + packet, images)
        if problems:
            issues = "Last revision was invalid: " + str(problems)
            history.append({"stage": i+1, "problems": problems})
        else:
            rows = practice_panels(backend, cand, stage / "qwen", layouts)
            rank = panel_score(rows, layouts)
            advanced = rank > best
            history.append({"stage": i+1, "version": version(cand), "rank": rank, "advanced": advanced})
            if advanced:
                current, current_rows, best = cand, rows, rank
                issues = ""
            else:
                messages = []
                for line in (stage / "sol.log").read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.startswith("{"):
                        try:
                            item = json.loads(line).get("item", {})
                        except ValueError:
                            continue
                        if item.get("type") == "agent_message":
                            messages.append(item.get("text", ""))
                issues = ("Prior edit did not improve paired practice. Its official wins by layout were "
                          f"{[[r['success'] for r in rep] for rep in rows]}. The last rejected skill "
                          f"edits were in {changed_files(current, cand)}. Sol's last change summary: "
                          + (messages[-1][:1600] if messages else "unavailable"))
        write(root / "practice_history.json", history)
    passed = best[0] >= config["practice_wins_each"] and best[1] >= config["repeated_wins"]
    result = {"practice_passed": passed, "ready": False, "practice_history": history,
              "candidate_version": version(current), "candidate_path": str(current.resolve())}
    if passed:
        cand = freeze(current, root / "confirmation/frozen", [TASK])
        arms = {"seed": seed, "candidate": cand}
        results = {arm: [] for arm in arms}
        for i, j in enumerate(holdout):
            for arm in (("seed", "candidate") if i % 2 == 0 else ("candidate", "seed")):
                results[arm].append(run_case(backend, arms[arm], root / f"confirmation/layout_{j}/{arm}", TASK, j))
        wins = {arm: sum(r["success"] for r in rows) for arm, rows in results.items()}
        if len({r["episode_id"] for rows in results.values() for r in rows}) != 2 * len(holdout):
            raise ValueError("Duplicate confirmation episode")
        result.update(confirmation_wins=wins, ready=wins["candidate"] - wins["seed"] >= config["confirmation_gain"])
        write(root / "confirmation/results.json", results)
    write(root / "readiness.json", result)
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_bytes())
    base = Path(config["runtime_config"])
    runtime = yaml.safe_load(base.read_bytes())
    root = Path(config["output"])
    with run_lock(root):
        # Persistent signature prevents reuse across changed experiment settings and runtime code.
        src = Path(__file__).parent
        inputs = [args.config, base, Path(runtime["split"]), Path(__file__), src/"pickup_practice.py",
                  src/"reviewers.py", src/"library.py", src/"backends.py", *sorted((src/"native").glob("*.py"))]
        hashes = {str(p.resolve()): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
        receipt = root / "input_hashes.json"
        if receipt.exists() and read(receipt) != hashes:
            raise ValueError("Campaign inputs changed; refusing to mix evidence")
        write(receipt, hashes)
        readiness(config, runtime, root)


if __name__ == "__main__":
    main()
