"""The learning loop and the held-out evaluation.

Each iteration: run the router on the train tasks (learn corpus), hand the results to one reviewer,
statically check its proposal, then compare it against the current library on fresh gate episodes
(gate corpus). Only an accepted proposal becomes the next library. Test tasks are never run here.
"""
import json
from pathlib import Path
import shutil
import subprocess
import time

from .backends import EpisodeResult, success_by_task
from .gate import Verdict, compare
from .library import PARTS, changed_files, check, snapshot, version
from .native.program import prompt_parts
from .practice_batches import read_practice_batches
from .reviewers import write_packet
from .splits import load_split


def _checkpoint(current, run_dir, seen):
    count = len(seen)
    folder = run_dir / "checkpoints" / f"after_{count}_tasks"
    frozen = snapshot(current, folder / "library", seen)
    _dump(folder / "checkpoint.json", {"tasks_seen": list(seen), "library_version": version(frozen)})


def _dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def _results_json(results):
    return [vars(r) for r in results]


def _run_batch(backend, tasks, corpus, episodes, workspace, output, stage, first_layout=0):
    """Keep the identity of this measurement with its episode logs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if not (output / "batch_context.json").exists():   # it exists when an interrupted batch is continued
        _dump(output / "batch_context.json", dict(stage=stage, corpus=corpus, first_layout=first_layout,
                                                  episodes_per_task=episodes))
    return backend.run(tasks, corpus, episodes, workspace, output, first_layout=first_layout)


def learn(split, seed_library, run_dir, backend, reviewers, iterations, max_task_drop=1, require_gain=False,
          sequential=False, practice_schedule=None):
    run_dir = Path(run_dir)
    if run_dir.exists():
        raise FileExistsError(f"{run_dir} exists; use a fresh run directory")
    batches = None
    if practice_schedule is not None:
        if sequential or iterations != 24:
            raise ValueError("The mixed schedule needs 24 batches and cannot use sequential mode")
        schedule_bytes = Path(practice_schedule).read_bytes()
        batches = read_practice_batches(schedule_bytes.decode("utf-8-sig"), split)
    staged = sequential or batches is not None
    initial_tasks = [] if staged else split.train
    if sequential and not 1 <= iterations <= len(split.train):
        raise ValueError("visit each training task at most once")
    current = snapshot(seed_library, run_dir / "library", initial_tasks)
    blocked = split.held_out + split.train if batches is not None else split.held_out
    problems = check(current, initial_tasks, blocked)
    if problems:
        raise ValueError(f"Seed library fails static checks: {problems}")
    split.save(run_dir / "split.yaml")
    if batches is not None:
        (run_dir / "practice_schedule.csv").write_bytes(schedule_bytes)
    if staged:
        _checkpoint(current, run_dir, [])
    seen = []
    first_phase_results = {}
    gate_cache = {}
    ledger = run_dir / "ledger.jsonl"

    def gate_results(library, tag, seen):
        key = (version(library), tuple(seen))
        if key not in gate_cache:
            workspace = snapshot(library, run_dir / "gate" / f"{len(seen)}_{tag}_{key[0]}" / "workspace", seen)
            gate_cache[key] = _run_batch(backend, seen, split.corpora["gate"], split.episodes["gate"],
                                         workspace, workspace.parent / "out", "train_validation", split.gate_layout_start)
        return gate_cache[key]

    for k in range(iterations):
        it = run_dir / "iterations" / f"k{k:03d}"
        previous = seen
        if batches is not None:
            batch = batches[k]
            practice = [task for task, _ in batch.cases]
            seen = [t for t in split.train if t in previous or t in practice]
        else:
            seen = split.train[:k + 1] if sequential else split.train
            practice = seen[-1:] if sequential else seen
        new_tasks = [t for t in practice if t not in previous]
        workspace = snapshot(current, it / "learn_workspace", seen)
        if staged and new_tasks:
            # Independent of practice and adoption. The reviewer only gets the practice packet below.
            first_layout = split.gate_layout_start + split.episodes["gate"]
            for label, library in (("before_practice", workspace), ("zero_task_baseline", run_dir / "checkpoints/after_0_tasks/library")):
                if not k and label == "zero_task_baseline":
                    continue  # The first pre-practice library is the zero-task snapshot.
                probe = snapshot(library, it / label / "workspace", previous)
                scores = _run_batch(backend, new_tasks, split.corpora["gate"], split.episodes["gate"],
                                    probe, it / label / "out", label, first_layout)
                _dump(it / label / "scores.json", _results_json(scores))
        replay = []
        if batches is None:
            results = _run_batch(backend, practice, split.corpora["learn"], split.episodes["learn"],
                                 workspace, it / "learn_out", "practice")
        else:
            results = []
            for task, layout in batch.cases:
                case = _run_batch(backend, [task], split.corpora["learn"], 1, workspace,
                                  it / "learn_out" / f"case_{len(results) + 1}", "practice", layout)
                if len(case) != 1 or (case[0].task, case[0].layout) != (task, layout):
                    raise ValueError(f"Incomplete or mismatched practice result for {task} layout {layout}")
                results.extend(case)
            if batch.replay_batch is None:
                first_phase_results[k + 1] = results
            else:
                replay = first_phase_results[batch.replay_batch]
        _dump(it / "learn_results.json", _results_json(results))
        table = success_by_task(results)
        packet = write_packet(it / "packet.md", k, table, [r for r in results if not r.success],
                              practice_cases=results if batches is not None else None, replay_cases=replay)

        reviewer = reviewers[k % len(reviewers)]
        proposal = it / f"proposal_{reviewer.name}" / "library"
        shutil.copytree(current, proposal)
        returncode = reviewer.propose(proposal, packet, seen)
        changes = changed_files(current, proposal)
        blocked = list(split.held_out)
        if batches is not None:
            blocked.extend(t for t in split.train if t not in seen)
        problems = check(proposal, seen, blocked)
        if returncode != 0:
            verdict = Verdict(False, f"reviewer exited {returncode}", {}, {})
        elif not changes:
            verdict = Verdict(False, "reviewer changed nothing", {}, {})
        elif problems:
            verdict = Verdict(False, f"static check failed: {problems}", {}, {})
        else:
            verdict = compare(gate_results(current, "base", seen), gate_results(proposal, "candidate", seen),
                              max_task_drop, require_gain)
        _dump(it / "verdict.json", verdict.to_json())

        before = version(current)
        if verdict.accepted:
            current.rename(it / "library_before")
            shutil.copytree(proposal, current)
        entry = {"iteration": k, "reviewer": reviewer.name, "version_before": before,
                 "version_after": version(current), "changed": changes, "accepted": verdict.accepted,
                 "reason": verdict.reason,
                 "learn_success": sum(r.success for r in results), "learn_episodes": len(results)}
        if batches is not None:
            entry.update(batch=k + 1, practice_cases=batch.cases, replay_source_batch=batch.replay_batch,
                         replay_cases_supplied=len(replay))
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")
        if (batches is not None and k + 1 in (12, 24)) or (sequential and len(seen) in (12, len(split.train))):
            _checkpoint(current, run_dir, seen)
    return current


def evaluate(split, library, out_dir, backend, which="test"):
    """Score the frozen library once on the test (or diagnostic) tasks. Held-out tasks get no task profile."""
    tasks = {"test": split.test, "diagnostic": split.diagnostic}[which]
    if not tasks:
        raise ValueError(f"The split has no {which} tasks")
    out_dir = Path(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} exists; use a fresh output directory")
    problems = check(library, split.train, split.held_out)
    if problems:
        raise ValueError(f"Library fails static checks: {problems}")
    workspace = snapshot(library, out_dir / "workspace", split.train)
    results = _run_batch(backend, tasks, split.corpora["test"], split.episodes["test"],
                         workspace, out_dir / "out", which)
    table = success_by_task(results)
    summary = {"library_version": version(library), "split": split.name, "set": which, "corpus": split.corpora["test"],
               "per_task": {t: {"success": w, "episodes": n} for t, (w, n) in table.items()},
               "success_rate": sum(r.success for r in results) / len(results)}
    _dump(out_dir / "summary.json", summary)
    _dump(out_dir / "results.json", _results_json(results))
    return summary


def compare_checkpoints(split, run_dir, out_dir, backend):
    """Evaluate frozen checkpoints on one paired test panel, after training has finished."""
    run_dir, out_dir = Path(run_dir), Path(out_dir)
    if split != load_split(run_dir / "split.yaml") or len(split.train) != 24:
        raise ValueError("Expected the same 24-task split used for training")
    checkpoints = {}
    for count in (0, 12, 24):
        folder = run_dir / "checkpoints" / f"after_{count}_tasks"
        record = json.loads((folder / "checkpoint.json").read_text(encoding="utf-8"))
        library = folder / "library"
        if record["tasks_seen"] != split.train[:count] or version(library) != record["library_version"]:
            raise ValueError(f"Checkpoint provenance mismatch at {count} tasks")
        checkpoints[count] = library
    out_dir.mkdir(parents=True, exist_ok=False)
    panel = {(task, i) for task in split.test for i in range(split.episodes["test"])}
    scores = {}
    for count, library in checkpoints.items():
        dest = out_dir / f"after_{count}_tasks"
        evaluate(split, library, dest, backend)
        rows = json.loads((dest / "results.json").read_text(encoding="utf-8"))
        by_case = {(r["task"], r["layout"]): r["success"] for r in rows}
        if set(by_case) != panel or len(rows) != len(panel) or not all(isinstance(v, bool) for v in by_case.values()):
            raise ValueError(f"Incomplete or invalid paired test panel at {count} tasks")
        scores[count] = by_case
    result = {"corpus": split.corpora["test"], "cases_per_checkpoint": len(panel),
              "successes": {str(n): sum(data.values()) for n, data in scores.items()}, "paired_changes": {}}
    for before, after in ((0, 12), (12, 24), (0, 24)):
        gains = sum(not scores[before][c] and scores[after][c] for c in panel)
        losses = sum(scores[before][c] and not scores[after][c] for c in panel)
        result["paired_changes"][f"{before}_to_{after}"] = {
            "gains": gains, "losses": losses, "percentage_points": 100 * (gains - losses) / len(panel)}
    _dump(out_dir / "comparison.json", result)
    return result


# One task practised on its own layouts and tested on other layouts of the same task, with the three
# published layout groups used as in AMP1's few-shot protocol: practise on one, select on another, report on a third.
PRACTICE_CORPORA = {"learn": "robodojo-seed0", "gate": "robodojo-seed1", "test": "robodojo-seed2"}
PRACTICE_EPISODES = {"learn": 5, "gate": 5, "test": 10}


def _paired(base, candidate):
    """Successes and summed scores of two result lists, counted on the layouts both have."""
    base, candidate = ({r.layout: r for r in rows} for rows in (base, candidate))
    layouts = sorted(set(base) & set(candidate))
    return layouts, *([sum(rows[i].success for i in layouts), round(sum(rows[i].score or 0 for i in layouts), 6)]
                      for rows in (base, candidate))


class ReviewerUnavailable(RuntimeError):
    """The reviewer delivered no proposal (for example its usage limit ran out). Resume the run later."""


def practice(task, seed_library, run_dir, backend, reviewer, rounds, corpora=None, episodes=None, resume=False):
    """Learn a library for one task and report it on layouts of that task it never practised.

    Each round the router practises on new layouts of the learn group, the reviewer proposes a library, and
    the proposal replaces the current one only if it does strictly better on the gate group: more successes,
    or as many with a higher summed score. The test group is run twice only, with the seed library before
    any practice and with the final library after it, on the same layouts.

    With `resume`, an interrupted run continues in its directory: finished batches and finished episodes
    are read back, a review that did not finish is asked again, and nothing that finished is run twice.
    A reviewer that fails or changes nothing stops the run instead of costing a round.
    """
    corpora, episodes = corpora or PRACTICE_CORPORA, episodes or PRACTICE_EPISODES
    if len(set(corpora.values())) != 3:
        raise ValueError("Practice, selection and test need three different layout groups")
    run_dir = Path(run_dir)
    if run_dir.exists() and not resume:
        raise FileExistsError(f"{run_dir} exists; resume it or use a fresh run directory")
    seed, current, ledger = run_dir / "seed_library", run_dir / "library", run_dir / "ledger.jsonl"

    def copy_in(make, destination):
        """Create a directory in one step, so an interruption never leaves half of it in place."""
        staging = destination.with_name(destination.name + ".incoming")
        if staging.exists():
            shutil.rmtree(staging)
        make(staging)
        staging.rename(destination)

    def aside(path):
        """Keep what an interrupted step left, out of the way."""
        if path.exists():
            path.rename(path.with_name(f"{path.name}.interrupted_{int(time.time())}"))

    if not seed.exists():
        copy_in(lambda to: snapshot(seed_library, to, [task]), seed)
    problems = check(seed, [task], [])
    if problems:
        raise ValueError(f"Seed library fails static checks: {problems}")
    if not current.exists() and not list(run_dir.glob("rounds/*/library_before")):
        copy_in(lambda to: snapshot(seed, to, [task]), current)

    def run(library, folder, group, stage, first_layout=0):
        if (folder / "results.json").is_file():
            return [EpisodeResult(**row) for row in json.loads((folder / "results.json").read_text(encoding="utf-8"))]
        if not (folder / "workspace").exists():
            folder.mkdir(parents=True, exist_ok=True)
            copy_in(lambda to: snapshot(library, to, [task]), folder / "workspace")
        results = _run_batch(backend, [task], corpora[group], episodes[group], folder / "workspace", folder / "out",
                             stage, first_layout)
        _dump(folder / "results.json", _results_json(results))
        return results

    def adopt(it, proposal):
        """Replace the current library with an accepted proposal; safe to repeat after an interruption."""
        if not (it / "library_before").exists():
            current.rename(it / "library_before")
        if not current.exists():
            copy_in(lambda to: shutil.copytree(proposal, to), current)

    def library_only(review, proposal):
        """Move what the reviewer's own tools left beside the library parts (a `.claude` folder of hook
        records, for example) out of the proposal. It is kept next to it; it is no part of the library."""
        for entry in list(proposal.iterdir()):
            if entry.name not in PARTS:
                (review / "outside_library").mkdir(exist_ok=True)
                entry.rename(review / "outside_library" / f"{entry.name}_{int(time.time())}")

    def log(**entry):
        with ledger.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(entry) + "\n")

    before = run(seed, run_dir / "test_before", "test", "test_before")
    finished = {json.loads(line)["round"] for line in ledger.read_text(encoding="utf-8").splitlines()} if ledger.exists() else set()
    for k in range(rounds):
        it = run_dir / "rounds" / f"r{k + 1}"
        review = it / f"proposal_{reviewer.name}"
        proposal = review / "library"
        if k + 1 in finished:
            continue
        if (it / "library_before").exists():   # interrupted while adopting an accepted proposal
            adopt(it, proposal)
            log(round=k + 1, reviewer=reviewer.name, accepted=True, version_after=version(current),
                reason="adoption completed after an interruption")
            continue
        first = k * episodes["learn"]
        results = run(current, it / "practice", "learn", "practice", first)
        if all(r.success for r in results):
            _dump(it / "verdict.json", {"accepted": False, "reason": "practice succeeded on every layout; no review"})
            break
        if not (review / "review_done.json").is_file():
            for leftover in (review, it / "tries", it / "try_programs"):
                aside(leftover)
            packet = write_packet(it / "packet.md", k, success_by_task(results), [r for r in results if not r.success])
            shutil.copytree(current, proposal)
            try:
                returncode = reviewer.propose(proposal, packet, [task], task=task, round_dir=it.resolve().as_posix(),
                                              first_layout=first, last_layout=first + episodes["learn"] - 1)
            except subprocess.TimeoutExpired:
                returncode = "after its time limit"
            library_only(review, proposal)
            if returncode != 0 or not changed_files(current, proposal):
                raise ReviewerUnavailable(f"{task} round {k + 1}: the reviewer exited {returncode} and "
                                          f"{'changed nothing' if returncode == 0 else 'did not finish'}; "
                                          f"see {review / (reviewer.name + '.log')}")
            _dump(review / "review_done.json", {"returncode": returncode})
        library_only(review, proposal)
        changes = changed_files(current, proposal)
        problems = check(proposal, [task], []) if changes else ["the reviewer changed nothing in the library"]
        if not problems:
            try:   # a library the router cannot load would fail every episode for a reason unrelated to its skills
                prompt_parts(proposal, task)
            except Exception as error:  # noqa: BLE001
                problems.append(f"the router cannot load this library: {type(error).__name__}: {error}")
        if problems:
            verdict = Verdict(False, f"static check failed: {problems}", {}, {})
        else:
            layouts, base, candidate = _paired(run(current, run_dir / "gate" / version(current), "gate", "selection"),
                                               run(proposal, run_dir / "gate" / version(proposal), "gate", "selection"))
            sides = [dict(layouts=layouts, successes=n, score=s) for n, s in (base, candidate)]
            verdict = Verdict(bool(layouts) and candidate > base,
                              f"successes and score {candidate} vs {base} on {len(layouts)} common layouts", *sides)
        _dump(it / "verdict.json", verdict.to_json())
        version_before = version(current)
        if verdict.accepted:
            adopt(it, proposal)
        log(round=k + 1, reviewer=reviewer.name, version_before=version_before, version_after=version(current),
            changed=changes, accepted=verdict.accepted, reason=verdict.reason,
            practice_success=sum(r.success for r in results), practice_episodes=len(results))
    learned = version(current) != version(seed)
    after = run(current, run_dir / "test_after", "test", "test_after") if learned else before
    layouts, base, final = _paired(before, after)
    summary = {"task": task, "corpora": corpora, "library_changed": learned, "common_test_layouts": layouts,
               "before": {"successes": base[0], "score": base[1], "episodes": len(before)},
               "after": {"successes": final[0], "score": final[1], "episodes": len(after)}}
    _dump(run_dir / "summary.json", summary)
    return summary
