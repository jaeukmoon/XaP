"""Compare two Q8 pickup runs on identical, complete seed-0 panels."""
import argparse
import json
from pathlib import Path
from statistics import mean

from rsl.library import version


def load_run(root):
    report = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    if version(root / "library") != report["version"]:
        raise ValueError(f"Changed library snapshot: {root}")
    if report["task"] != "general_pickup" or report["seed"] != 0 or report["step_limit"] != 200:
        raise ValueError(f"Unexpected task, seed or budget: {root}")
    if report["model"]["model_type"] != "Q8_0":
        raise ValueError(f"Expected Q8_0: {root}")
    return report


def cases(root, report, panel, allow_unscorable=False):
    layouts = list(range(5)) if panel == "practice" else list(range(5, 10))
    rows = [r for r in report["episodes"] if r["stage"] == panel]
    missing = [r["layout"] for r in report.get("unscorable", []) if r["stage"] == panel] if allow_unscorable else []
    if report[panel + "_layouts"] != layouts or sorted([r["layout"] for r in rows] + missing) != layouts:
        raise ValueError(f"Incomplete or unexpected {panel} panel: {root}")
    for layout in missing:
        for parent in (root, root / "reset_retry"):
            case = parent / panel / str(layout)
            native = json.loads((case / "native/evaluation_outcome.json").read_text(encoding="utf-8"))
            if ((case / "episode.json").exists() or (case / "router.jsonl").exists()
                    or native.get("status") != "invalid_native_layout" or native.get("error_type") != "UnStableError"
                    or native.get("complete") is not False):
                raise ValueError(f"Unverified pre-action reset failure: {case}")
    records = {}
    for row in rows:
        layout = row["layout"]
        attempt = row.get("reset_attempt", 1)
        if attempt not in (1, 2):
            raise ValueError("Unexpected reset attempt")
        case = (root if attempt == 1 else root / "reset_retry") / panel / str(layout)
        episode = json.loads((case / "episode.json").read_text(encoding="utf-8"))
        native = json.loads((case / "native/evaluation_outcome.json").read_text(encoding="utf-8"))
        if native != episode["native"]:
            raise ValueError(f"Native record differs: {case}")
        if native.get("complete") and native.get("valid_for_success_rate"):
            success = native.get("native_success")
        elif native.get("reason") == "router_stopped" and native.get("complete") is False:
            success = False
        else:
            raise ValueError(f"Unclassified native outcome: {case}")
        if (type(success) is not bool or row["success"] is not success or episode["success"] is not success
                or native["native_step_limit"] != 200 or native["native_control_steps"] != row["steps"]
                or not 0 <= row["steps"] <= 200 or row["steps"] != episode["steps"]):
            raise ValueError(f"Scoring mismatch: {case}")
        fingerprint = case / "native/initial_observation_fingerprint.json"
        fields = json.loads(fingerprint.read_text(encoding="utf-8"))["fields"] if fingerprint.exists() else {}
        records[layout] = dict(row, initial_observation_sha256={k: v["sha256"] for k, v in fields.items()})
    return records


def describe(rows):
    return dict(wins=sum(r["success"] for r in rows), episodes=len(rows),
                control_steps=sum(r["steps"] for r in rows),
                router_requests=sum(r["model_requests"]["router"] for r in rows),
                vision_requests=sum(r["model_requests"]["vision"] for r in rows),
                elapsed_seconds=round(sum(r["elapsed_seconds"] for r in rows), 2))


def compare(before_dir, after_dir, panels, allow_unscorable=False):
    before, after = load_run(before_dir), load_run(after_dir)
    for key in ("model", "config_sha256", "task", "seed", "step_limit"):
        if before[key] != after[key]:
            raise ValueError(f"Unmatched {key}")
    result = dict(task=before["task"], seed=before["seed"], step_limit=before["step_limit"],
                  model=before["model"], config_sha256=before["config_sha256"],
                  before_version=before["version"], after_version=after["version"], panels={})
    for panel in panels:
        a = cases(before_dir, before, panel, allow_unscorable)
        b = cases(after_dir, after, panel, allow_unscorable)
        keys = sorted(a.keys() & b.keys())
        missing = sorted(set(before[panel + "_layouts"]) - set(keys))
        if not keys:
            raise ValueError("No matched native episodes")
        a, b = {k: a[k] for k in keys}, {k: b[k] for k in keys}
        paired = [{"layout": k, "before": a[k], "after": b[k]} for k in keys]
        fingerprints = {}
        for field in ("instruction", "states", "eef_positions", "eef_quaternions_wxyz",
                      "remaining_steps", "cam_high", "cam_left_wrist", "cam_right_wrist"):
            hashes = [(a[k]["initial_observation_sha256"].get(field),
                       b[k]["initial_observation_sha256"].get(field)) for k in keys]
            measured = [(x, y) for x, y in hashes if x and y]
            fingerprints[field] = dict(pairs=len(measured), exact_matches=sum(x == y for x, y in measured))
        if fingerprints["instruction"]["exact_matches"] != fingerprints["instruction"]["pairs"]:
            raise ValueError("Native task instructions differ between paired runs")
        improved = [k for k in a if not a[k]["success"] and b[k]["success"]]
        lost = [k for k in a if a[k]["success"] and not b[k]["success"]]
        joint = [k for k in a if a[k]["success"] and b[k]["success"]]
        result["panels"][panel] = dict(before=describe(list(a.values())), after=describe(list(b.values())),
            gain_percentage_points=100 * (len(improved) - len(lost)) / len(a),
            failure_to_success=improved, success_to_failure=lost, both_success=joint,
            mean_steps_after_minus_before_on_joint_successes=(
                round(mean(b[k]["steps"] - a[k]["steps"] for k in joint), 2) if joint else None),
            scheduled=len(before[panel + "_layouts"]), unpaired_layouts=missing,
            initial_observation_agreement=fingerprints, pairs=paired)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", required=True, type=Path)
    parser.add_argument("--after", required=True, type=Path)
    parser.add_argument("--panel", choices=("practice", "validation", "both"), default="both")
    parser.add_argument("--allow-unscorable", action="store_true", help="Report common valid cases after documented reset failures.")
    parser.add_argument("--out", type=Path, help="Save matched episodes and aggregate metrics as JSON.")
    args = parser.parse_args()
    panels = ("practice", "validation") if args.panel == "both" else (args.panel,)
    result = compare(args.before, args.after, panels, args.allow_unscorable)
    for panel, entry in result["panels"].items():
        a, b = entry["before"], entry["after"]
        if entry["unpaired_layouts"]:
            print(f"{panel}: matched {a['episodes']}/{entry['scheduled']} scheduled layouts; "
                  f"unpaired {entry['unpaired_layouts']}")
        print(f"{panel}: {a['wins']}/{a['episodes']} -> {b['wins']}/{b['episodes']} "
              f"({entry['gain_percentage_points']:+g} pp)")
        print(f"  Improved layouts {entry['failure_to_success']}; regressed layouts {entry['success_to_failure']}")
        print(f"  Router requests {a['router_requests']} -> {b['router_requests']}; "
              f"vision requests {a['vision_requests']} -> {b['vision_requests']}")
    if args.out:
        with args.out.open("x", encoding="utf-8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
