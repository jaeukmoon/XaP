"""Verify the fixed Q8 pickup panels and publish a qualifying frozen baseline."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

from compare_pickup_skills import cases, describe, load_run
from rsl.library import check, snapshot, version
from rsl.splits import load_split


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit(run, control):
    from rsl.native.program import require_observation_protocol
    for source in (run, control):
        if require_observation_protocol(source / "library") != "amp1_robodojo_rgb_proprio_no_calibration":
            raise ValueError("This published panel requires two no-calibration libraries")
    report, reference = load_run(run), load_run(control)
    if report["status"] not in {"passed", "insufficient_native_data", "validation_below_target"}:
        raise ValueError("The candidate must have completed both scheduled panels")
    if (report["threshold"] != 4 or report.get("all_layouts") or
            report["model"] != reference["model"] or report["config_sha256"] != reference["config_sha256"]):
        raise ValueError("Unexpected scoring policy, model identity, or router configuration")
    panels = {}
    for panel in ("practice", "validation"):
        rows = cases(run, report, panel, allow_unscorable=True)
        invalid = sorted(set(report[panel+"_layouts"]) - rows.keys())
        for layout in invalid:
            for parent in (run, run/"reset_retry"):
                attempt = parent/panel/str(layout)
                outcome = read(attempt/"native/evaluation_outcome.json")
                if outcome["valid_for_success_rate"] is not False or any((attempt/"native").glob("*/action_*.json")):
                    raise ValueError(f"Unverified pre-action reset failure in {attempt}")
        for layout, row in rows.items():
            parent = run if row.get("reset_attempt", 1) == 1 else run/"reset_retry"
            reset = read(parent/panel/str(layout)/"native/reset.json")["metadata"]
            if (reset["task"], reset["eval_seed"], reset["layout_id"]) != (report["task"], 0, layout):
                raise ValueError(f"Native reset identity mismatch for {panel} layout {layout}")
        totals = describe(list(rows.values()))
        if totals["wins"] != report[panel+"_wins"]:
            raise ValueError(f"Summary disagrees with native wins on {panel}")
        panels[panel] = dict(scheduled=5, scorable=len(rows), unscorable_layouts=invalid,
                             witnessed_wins=totals["wins"], lower_bound=totals["wins"]/5,
                             observed_rate=totals["wins"]/len(rows) if rows else None, cost=totals)
    return dict(eligible=all(panel["witnessed_wins"] >= 4 for panel in panels.values()), panels=panels,
                source_run=str(run), task=report["task"], seed=0, step_limit=200, version=report["version"],
                model=report["model"], config_sha256=report["config_sha256"],
                summary_sha256=sha256((run/"summary.json").read_bytes()).hexdigest(),
                scope="Pickup training panels only. New-task transfer requires the untouched task split.")


def publish(run, receipt, destination):
    if not receipt["eligible"]:
        raise ValueError("Four witnessed native wins per scheduled five are required")
    if destination.exists():
        raise FileExistsError(destination)
    with TemporaryDirectory(dir=destination.parent, prefix="pickup-freeze-") as temp:
        staged = Path(temp)/"baseline"
        frozen = snapshot(run/"library", staged/"library", [])
        problems = check(frozen, [], load_split("splits/agentic-v2.yaml").held_out)
        if problems or version(frozen) != receipt["version"]:
            raise ValueError((problems, "Frozen library failed verification"))
        (staged/"provenance.json").write_text(json.dumps(receipt, indent=2)+"\n", encoding="utf-8")
        copy2(run/"summary.json", staged/"summary.json")
        if sha256((staged/"summary.json").read_bytes()).hexdigest()!=receipt["summary_sha256"]:
            raise ValueError("Source run changed while freezing")
        staged.rename(destination)
    if version(destination/"library") != receipt["version"] or read(destination/"provenance.json") != receipt:
        raise ValueError("Published baseline verification failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, Path("runs/pickup_rgb_no_calibration_before"))
    print(json.dumps(result, indent=2))
    if not result["eligible"]:
        raise SystemExit(1)
    if not args.check_only:
        publish(args.run, result, Path("runs/pickup-rgb-no-calibration"))


if __name__ == "__main__":
    main()
