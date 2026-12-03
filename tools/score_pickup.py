"""Run a frozen pickup candidate on practice, then on disjoint train validation layouts."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

import yaml

from rsl.cli import _backend
from rsl.library import check, snapshot, version
from rsl.native.program import ChatRouter, VisionClient
from rsl.splits import load_split


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def invalid_reset(path):
    receipt = path / "native/evaluation_outcome.json"
    if not receipt.exists() or (path / "episode.json").exists() or (path / "router.jsonl").exists():
        return False
    native = json.loads(receipt.read_text(encoding="utf-8"))
    return (native.get("status") == "invalid_native_layout" and native.get("error_type") == "UnStableError"
            and native.get("complete") is False and native.get("valid_for_success_rate") is False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--all-layouts", action="store_true",
                        help="Measure both panels regardless of score, for a pre-development control.")
    parser.add_argument("--resume", action="store_true", help="Continue a stopped run using its identical frozen library.")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    split = load_split(config["split"])
    if split.train[0] != "general_pickup" or set(split.corpora.values()) != {"robodojo-seed0"}:
        raise ValueError("unexpected split or corpus")
    if args.resume:
        library = args.run / "library"
        if version(library) != version(args.candidate):
            raise ValueError("Resume candidate differs from the original snapshot")
    else:
        args.run.mkdir(parents=True, exist_ok=False)
        library = snapshot(args.candidate, args.run / "library", [])
    problems = check(library, [], split.held_out)
    if problems:
        raise ValueError(problems)
    tag = version(library)
    config_hash = hashlib.sha256(args.config.read_bytes()).hexdigest()
    backend = _backend(config)
    def model_identity():
        base_url = config["backend"]["router"]["base_url"].removesuffix("/v1")
        with urllib.request.urlopen(base_url + "/props", timeout=10) as response:
            props = json.load(response)
        model = Path(props["model_path"]).name
        if model != "Qwen3.5-9B-Q8_0.gguf":
            raise ValueError(f"Expected the verified Q8_0 GGUF, got {model}")
        return {"model_file": model, "model_type": props.get("model_ftype"), "server_build": props["build_info"],
                "sha256": "809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4"}
    identity = model_identity()
    rows = []
    report = dict(task="general_pickup", seed=0, version=tag, config_sha256=config_hash,
                  practice_layouts=list(range(5)), validation_layouts=list(range(5, 10)),
                  threshold=4, step_limit=200, episodes=rows, model=identity, status="running")
    if args.resume:
        previous = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
        for key in ("version", "config_sha256", "model", "seed", "task", "step_limit", "practice_layouts", "validation_layouts"):
            if previous[key] != report[key]:
                raise ValueError(f"Cannot resume a different {key}")
        if previous["status"] != "running" or previous.get("all_layouts", False) != args.all_layouts:
            raise ValueError("Prior run is terminal or uses a different panel policy")
        rows.extend(previous["episodes"])
    report["all_layouts"] = args.all_layouts
    report["unscorable"] = []
    counts = {"vision": 0, "router": 0}
    original_post = ChatRouter._post
    def count_request(self, messages):
        group = "router" if messages[0]["role"] == "system" else "vision"
        counts[group] += 1
        return original_post(self, messages)
    ChatRouter._post = count_request
    # Save only train practice observations for failure diagnosis.
    original_vision = VisionClient.__call__
    def observe(self, prompt, image):
        if stage != "practice":
            return original_vision(self, prompt, image)
        frames = output / "observations"
        frames.mkdir(exist_ok=True)
        frame = frames / f"{counts['vision']:03d}.png"
        frame.write_bytes(image)
        started = time.monotonic()
        reply = original_vision(self, prompt, image)
        with (frames / "vision_replies.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"frame": frame.name, "prompt": prompt, "reply": reply,
                                     "elapsed_s": time.monotonic() - started}) + "\n")
        return reply
    VisionClient.__call__ = observe
    save(args.run / "summary.json", report)
    for stage in ("practice", "validation"):
        wins = 0
        for layout in report[stage + "_layouts"]:
            if version(library) != tag or model_identity() != identity:
                raise ValueError("frozen library or model changed")
            counts.update(vision=0, router=0)
            primary = args.run / stage / str(layout)
            prior = [r for r in rows if (r["stage"], r["layout"]) == (stage, layout)]
            if prior:
                if len(prior) != 1:
                    raise ValueError("Duplicate scored layout")
                archived = (primary if prior[0].get("reset_attempt", 1) == 1 else
                            args.run / "reset_retry" / stage / str(layout))
                saved = json.loads((archived / "episode.json").read_text(encoding="utf-8"))
                if saved["success"] != prior[0]["success"] or saved["steps"] != prior[0]["steps"]:
                    raise ValueError("Stored episode does not match summary")
                wins += int(prior[0]["success"])
                continue
            before = time.monotonic()
            episode = None
            for attempt, output in enumerate((primary, args.run / "reset_retry" / stage / str(layout)), 1):
                if output.exists():
                    if invalid_reset(output):
                        continue
                    raise ValueError(f"Unexpected prior output without a scored row: {output}")
                try:
                    episode = backend.run_one("general_pickup", 0, layout, library, output)
                except RuntimeError:
                    if not invalid_reset(output):
                        raise
                    continue
                break
            if episode is None:
                report["unscorable"].append(dict(stage=stage, layout=layout, reason="invalid_native_layout", attempts=2))
                save(args.run / "summary.json", report)
                continue
            if model_identity() != identity:
                raise ValueError("model changed during scoring")
            record = json.loads((output / "episode.json").read_text(encoding="utf-8"))
            native = record["native"]
            if not native.get("valid_for_success_rate") and not (
                    native.get("reason") == "router_stopped" and not native.get("complete")):
                raise ValueError("unclassified native outcome; inspect environment before scoring")
            if native.get("native_step_limit") != 200 or not 0 <= record["steps"] <= 200:
                raise ValueError("invalid native control budget")
            row = dict(stage=stage, layout=layout, success=episode.success, steps=record["steps"],
                       router_decisions=record["calls"], model_requests=counts.copy(),
                       elapsed_seconds=round(time.monotonic()-before, 2), reset_attempt=attempt)
            rows.append(row)
            wins += int(episode.success)
            save(args.run / "summary.json", report)
            print(json.dumps(row if stage == "practice" else {"validation_completed":layout-4}), flush=True)
        report[stage + "_wins"] = wins
        if any(r["stage"] == stage for r in report["unscorable"]) and not args.all_layouts:
            report["status"] = "insufficient_native_data"
            break
        if not args.all_layouts and wins < report["threshold"]:
            report["status"] = stage + "_below_target"
            break
    else:
        report["status"] = "insufficient_native_data" if report["unscorable"] else ("measured" if args.all_layouts else "passed")
    if version(library) != tag:
        raise ValueError("library changed during scoring")
    save(args.run / "summary.json", report)
    from rsl.native.experiment_metadata import export
    export(args.run, args.run / "metadata")
    print(report["status"], tag, flush=True)


if __name__ == "__main__":
    main()
