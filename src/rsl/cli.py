"""Command line: make splits, check a library, run the learning loop, evaluate on the test split."""
import argparse
import json
from pathlib import Path
import traceback

import yaml

from . import splits
from .backends import AmpBackend, NativeBackend
from .catalog import load_catalog
from .library import check
from .loop import ReviewerUnavailable, compare_checkpoints, evaluate, learn, practice
from .reviewers import CommandReviewer


def _backend(config):
    spec = dict(config["backend"])
    kind = spec.pop("kind")
    if kind == "amp":
        return AmpBackend(**spec)
    if kind == "native":
        return NativeBackend(**spec)
    raise ValueError(f"Unknown backend kind: {kind}")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="rsl")
    sub = parser.add_subparsers(dest="command", required=True)

    make = sub.add_parser("split", help="create a train/test split")
    make.add_argument("strategy", choices=["stratified", "holdout", "explicit"])
    make.add_argument("--name", required=True)
    make.add_argument("--out", required=True)
    make.add_argument("--test-fraction", type=float, default=0.3)
    make.add_argument("--seed", type=int, default=0)
    make.add_argument("--category")
    make.add_argument("--train", help="comma-separated task ids (explicit)")
    make.add_argument("--test", help="comma-separated task ids (explicit)")

    show = sub.add_parser("show", help="print a split by category")
    show.add_argument("split")

    lint = sub.add_parser("check", help="static checks of a library against a split")
    lint.add_argument("--split", required=True)
    lint.add_argument("--library", default="library")

    run = sub.add_parser("learn", help="run the learning loop")
    run.add_argument("--config", required=True)

    score = sub.add_parser("evaluate", help="score a frozen library on the test split")
    score.add_argument("--config", required=True)
    score.add_argument("--library", required=True)
    score.add_argument("--out", required=True)
    score.add_argument("--set", choices=["test", "diagnostic"], default="test")

    paired = sub.add_parser("compare-checkpoints", help="score zero, twelve and twenty-four tasks on an identical test panel")
    paired.add_argument("--config", required=True)
    paired.add_argument("--out", required=True)

    drill = sub.add_parser("practice", help="per task: practise on one layout group, select on a second, report on a third")
    drill.add_argument("--config", required=True)
    drill.add_argument("--task", help="one task of the config's practice list; default: all of them in order")
    drill.add_argument("--resume", action="store_true", help="continue an interrupted run in the same run directory")

    one = sub.add_parser("episode", help="run one native episode with the backend's router (smoke test)")
    one.add_argument("--config", required=True)
    one.add_argument("--task", required=True)
    one.add_argument("--layout", type=int, default=0)
    one.add_argument("--corpus", default="robodojo-seed0")
    one.add_argument("--library", help="defaults to the seed library in the selected config")
    one.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    if args.command == "episode":
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        backend = _backend(config)
        from .backends import eval_seed_of
        result = backend.run_one(args.task, eval_seed_of(args.corpus), args.layout,
                                 Path(args.library or config["seed_library"]).resolve(),
                                 Path(args.out).resolve())
        print(json.dumps(vars(result), indent=2))
        return 0
    if args.command == "practice":
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        plan = config["practice"]
        if args.task and args.task not in plan["tasks"]:
            raise SystemExit(f"{args.task} is not in the config's practice tasks")
        spec = config["reviewers"][0]
        reviewer = CommandReviewer(spec["name"], spec["command"], spec.get("timeout_s", 3600), spec.get("instructions", ""))
        failed = []
        root = Path(config["run_dir"])
        for task in [args.task] if args.task else plan["tasks"]:
            if args.resume and (root / task / "summary.json").is_file():
                print(f"{task}: already finished", flush=True)
                continue
            # One task must not cost the others: its error is kept beside its run and the next task starts.
            try:
                summary = practice(task, config["seed_library"], root / task, _backend(config), reviewer,
                                   plan["rounds"], plan.get("corpora"), plan.get("episodes"), resume=args.resume)
                print(json.dumps(summary, indent=2), flush=True)
            except ReviewerUnavailable as error:
                # The next task would meet the same reviewer: stop here and continue later with --resume.
                print(f"STOPPED, resume later with --resume: {error}", flush=True)
                return 2
            except Exception as error:  # noqa: BLE001
                failed.append(task)
                root.mkdir(parents=True, exist_ok=True)
                (root / f"{task}.error.txt").write_text(traceback.format_exc(), encoding="utf-8")
                print(f"{task} stopped: {type(error).__name__}: {error}", flush=True)
        return 1 if failed else 0
    if args.command == "split":
        if args.strategy == "stratified":
            split = splits.stratified(args.name, args.test_fraction, args.seed)
        elif args.strategy == "holdout":
            split = splits.holdout_category(args.name, args.category)
        else:
            split = splits.explicit(args.name, args.train.split(","), args.test.split(","))
        split.save(args.out)
        print(f"{args.out}: {len(split.train)} train, {len(split.test)} test")
    elif args.command == "show":
        split = splits.load_split(args.split)
        for category, members in load_catalog().items():
            train = [t for t in members if t in split.train]
            test = [t for t in members if t in split.test]
            diagnostic = [t for t in members if t in split.diagnostic]
            excluded = [t for t in members if t in split.excluded]
            print(f"{category}: train {train} | test {test} | diagnostic {diagnostic} | excluded {excluded}")
    elif args.command == "check":
        split = splits.load_split(args.split)
        problems = check(args.library, split.train, split.held_out)
        print("\n".join(problems) or "OK")
        return 1 if problems else 0
    else:
        config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        split = splits.load_split(config["split"])
        backend = _backend(config)
        if args.command == "learn":
            reviewers = [CommandReviewer(r["name"], r["command"], r.get("timeout_s", 3600), r.get("instructions", ""))
                         for r in config["reviewers"]]
            gate = config.get("gate", {})
            library = learn(split, config["seed_library"], config["run_dir"], backend, reviewers,
                            config["iterations"], gate.get("max_task_drop", 1), gate.get("require_gain", False),
                            sequential=config.get("sequential", False),
                            practice_schedule=config.get("practice_schedule"))
            print(f"final library: {library}")
        elif args.command == "compare-checkpoints":
            print(json.dumps(compare_checkpoints(split, config["run_dir"], args.out, backend), indent=2))
        else:
            print(json.dumps(evaluate(split, args.library, args.out, backend, args.set), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
