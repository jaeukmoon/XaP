"""Export native experiment metadata from recorded episodes and pre-action reset failures."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import statistics
from tempfile import NamedTemporaryFile


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(content)
    Path(temp.name).replace(path)


def export(root, out):
    batches = {p.parent: read(p) for p in root.rglob("batch_context.json")}
    reports = {}
    indexed = {}
    for path in root.rglob("summary.json"):
        if path.parent.name == "native":
            continue
        report = read(path)
        if not isinstance(report, dict) or not {"episodes", "practice_layouts", "validation_layouts", "version"} <= report.keys():
            continue
        reports[path.parent] = report
        for row in report["episodes"]:
            parent = path.parent if row.get("reset_attempt", 1) == 1 else path.parent / "reset_retry"
            indexed[parent / row["stage"] / str(row["layout"])] = row

    episodes = []
    all_cases = {p.parent.parent for p in root.rglob("evaluation_outcome.json") if p.parent.name == "native"}
    all_cases.update(p.parent for p in root.rglob("experiment_metadata.json"))
    for case in sorted(all_cases):
        native_path = case / "native/evaluation_outcome.json"
        native = read(native_path)
        episode = read(case / "episode.json")
        live = read(case / "experiment_metadata.json")
        invalid = native.get("status") == "invalid_native_layout"
        infra_error = live.get("error_type") and not episode
        if not episode and not invalid and not infra_error:
            continue  # A skill-session probe or a policy episode still finalizing.
        run = next((parent for parent in case.parents if parent in reports), None)
        report = reports.get(run, {})
        row = indexed.get(case, {})
        batch = next((parent for parent in case.parents if parent in batches), None)
        phase = row.get("stage") or (batches[batch]["stage"] if batch is not None else None)
        if run:
            pieces = case.relative_to(run).parts
            phase = phase or next((s for s in pieces if s in ("practice", "validation")), None)
        reset = read(native_path.parent / "reset.json")
        reset_meta = reset.get("metadata", {})
        fingerprint = read(native_path.parent / "initial_observation_fingerprint.json")
        full_path = case.relative_to(root).as_posix()
        task = live.get("task") or report.get("task") or reset_meta.get("task")
        layout = live.get("layout", row.get("layout", reset_meta.get("layout_id")))
        if layout is None and run and case.name.isdigit():
            layout = int(case.name)
        log = case / "router.jsonl"
        turns = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()] if log.exists() else []
        if episode and (not log.is_file() or len(turns) != episode["calls"] or episode["native"] != native):
            raise ValueError(f"Router trace or native outcome does not match {case}")
        if invalid and turns:
            raise ValueError(f"Invalid reset has policy actions: {case}")
        selected, invoked = Counter(), Counter()
        skill_times = Counter()
        skill_results = defaultdict(Counter)

        timeline = []

        def record(skill, ok, seconds=None, start=None, end=None):
            if start is not None and (end is None or end < start):
                raise ValueError(f"Invalid skill step range in {case}")
            invoked[skill] += 1
            skill_results[skill]["ok" if ok is True else "failed" if ok is False else "unknown"] += 1
            if seconds is not None:
                skill_times[skill] += seconds
            timeline.append(dict(router_turn=turn_number, skill=skill, ok=ok, seconds=seconds,
                                 start_step=start, end_step=end,
                                 steps=end - start if start is not None else None))

        coverage = "instrumented" if turns and all("executed_skills" in t for t in turns) else "reconstructed"
        if invalid:
            coverage = "no_policy_started"
        for turn_number, turn in enumerate(turns, 1):
            name = turn["call"]["tool"]
            selected[name] += 1
            if "executed_skills" in turn:
                for event in turn["executed_skills"]:
                    record(event["skill"], event["ok"], event["seconds"], event["start_step"], event["end_step"])
                continue
            result = turn.get("result", {})
            if name == "run_cell":
                history = result.get("measured", {}).get("calls")
                if history is None:
                    coverage = "partial_cell_history"
                for call in history or []:
                    record(call["skill"], call.get("result", {}).get("ok"))
            elif name not in ("done", "give_up") and not result.get("why", "").startswith(("unknown tool", "bad arguments")):
                record(name, result.get("ok"), turn["skill_s"])
        requests = {}
        for kind in ("router", "vision"):
            detail = live.get(kind + "_http")
            count = (detail or {}).get("requests", row.get("model_requests", {}).get(kind))
            if invalid or live.get("failed_phase") in ("simulator_start", "reset") or (kind == "router" and live.get("router_kind") == "scripted"):
                count = 0
            if kind == "vision" and live.get("vision_enabled") is False:
                count = 0
            if detail and kind in row.get("model_requests", {}) and count != row["model_requests"][kind]:
                raise ValueError(f"Inconsistent {kind} request count: {case}")
            requests[kind] = count
        if batch is None:
            batch = next((p for p in case.parents if p.name == "out" and p.is_relative_to(root)), None)
        run_name = (run or batch).relative_to(root).as_posix() if run or batch else full_path.split("/")[0]
        episodes.append(dict(run=run_name,
            stage=phase, task=task, seed=live.get("eval_seed", report.get("seed", reset_meta.get("eval_seed"))),
            layout=layout, episode_id=reset.get("episode_id"), attempt_directory=full_path,
            initial_observation_sha256={k: v["sha256"] for k, v in fingerprint.get("fields", {}).items()},
            library_version=live.get("library_version") or report.get("version"),
            model=report.get("model") or live.get("router_model"), config_sha256=report.get("config_sha256"),
            status=native.get("status") or "runtime_error", reason=native.get("reason") or native.get("error_type") or live.get("error_type"),
            success=(episode["success"] if episode else None), native_score=native.get("native_score"),
            native_valid=native.get("valid_for_success_rate"), steps=episode.get("steps"),
            step_limit=native.get("native_step_limit"), wall_s=episode.get("wall_s", live.get("elapsed_s")),
            router_decisions=len(turns), model_requests=requests, selected_tools=dict(selected),
            skill_dispatches=dict(invoked), known_skill_seconds=dict(skill_times), skill_coverage=coverage,
            skill_results=dict(skill_results), skill_timeline=timeline,
            router_decision_seconds=sum(t["decide_s"] for t in turns),
            skill_execution_seconds=sum(t.get("skill_s", 0) for t in turns),
            trace=(full_path + "/router.jsonl" if log.exists() else None), runtime=live or None))
    if not episodes:
        raise ValueError("No native episodes or documented invalid resets")
    grouped = defaultdict(list)
    for e in episodes:
        grouped[e["run"], e["task"], e["stage"], e["library_version"], e["seed"],
                json.dumps(e["model"], sort_keys=True), e["config_sha256"]].append(e)
    groups = []
    for (run, task, stage, version, seed, model, config_hash), rows in grouped.items():
        scored = [e for e in rows if e["success"] is not None]
        wall = [e["wall_s"] for e in rows if e["wall_s"] is not None]
        skills, choices = Counter(), Counter()
        skill_time = Counter()
        skill_results = defaultdict(Counter)
        for e in rows:
            skills.update(e["skill_dispatches"])
            choices.update(e["selected_tools"])
            skill_time.update(e["known_skill_seconds"])
            for name, values in e["skill_results"].items():
                skill_results[name].update(values)
        totals = {}
        for kind in ("router","vision"):
            counts = [e["model_requests"][kind] for e in rows if e["model_requests"][kind] is not None]
            http = [(e["runtime"] or {}).get(kind + "_http") for e in rows]
            http = [h for h in http if h is not None]
            tokens = [h for h in http if h["requests_with_token_usage"]]
            totals[kind] = {"known_requests": sum(counts) if counts else None, "attempts_with_counts": len(counts),
                            "known_http_s": sum(h["http_s"] for h in http) if http else None,
                            "attempts_with_http_timing": len(http),
                            "requests_with_token_usage": sum(h["requests_with_token_usage"] for h in tokens),
                            "reported_input_tokens": sum(h["input_tokens_reported"] for h in tokens) if tokens else None,
                            "reported_output_tokens": sum(h["output_tokens_reported"] for h in tokens) if tokens else None}
        phases = defaultdict(list)
        for e in rows:
            for phase, seconds in (e["runtime"] or {}).get("phase_seconds", {}).items():
                phases[phase].append(seconds)
        groups.append(dict(run=run, task=task, stage=stage, library_version=version, seed=seed,
            model=json.loads(model), config_sha256=config_hash,
            attempts=len(rows), scored=len(scored), successes=sum(e["success"] for e in scored),
            invalid_resets=sum(e["status"] == "invalid_native_layout" for e in rows),
            unscored_attempts=len(rows)-len(scored), outcome_reasons=dict(Counter(e["reason"] for e in rows)),
            known_wall_s=sum(wall) if wall else None, timed_attempts=len(wall),
            median_known_wall_s=statistics.median(wall) if wall else None,
            phase_seconds={k: {"total":sum(v), "timed_attempts":len(v)} for k,v in phases.items()},
            steps=sum(e["steps"] for e in scored), router_decisions=sum(e["router_decisions"] for e in rows),
            model_requests=totals, selected_tools=dict(choices), skill_dispatches=dict(skills),
            skill_results=dict(skill_results), known_skill_seconds=dict(skill_time),
            router_decision_seconds=sum(e["router_decision_seconds"] for e in rows),
            skill_execution_seconds=sum(e["skill_execution_seconds"] for e in rows),
            partial_skill_traces=sum(e["skill_coverage"]=="partial_cell_history" for e in rows)))
    out.mkdir(parents=True, exist_ok=True)
    write(out / "episode-metadata.jsonl", "".join(json.dumps(e, ensure_ascii=False)+"\n" for e in episodes))
    write(out / "task-metadata.json", json.dumps(groups, indent=2, ensure_ascii=False)+"\n")
    return len(episodes), len(groups)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    print("Attempts, task groups:", *export(args.runs, args.out))
