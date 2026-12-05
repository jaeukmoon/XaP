"""Let a skill author try a library in the simulator with a fixed program, on a practice layout of a practised task.

  python tools/try_skill.py --config CONFIG --task TASK --layout N --library DIR --program FILE --out ROOT

FILE holds one program per router turn, separated by a line `# ---`. No model routes: this tests the
skills alone. Every try is one full episode and is kept under ROOT/NNN; `--max-tries` bounds how many
this ROOT may hold, so a review cannot spend the simulator without limit.
"""
import argparse
import json
from pathlib import Path
import sys

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsl import splits  # noqa: E402
from rsl.backends import eval_seed_of  # noqa: E402
from rsl.cli import _backend  # noqa: E402
from rsl.loop import PRACTICE_CORPORA  # noqa: E402
from rsl.library import check  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--layout", type=int, required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--program", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-tries", type=int, default=8)
    parser.add_argument("--layouts", default="0-4", help="practice layouts a try may use")
    options = parser.parse_args()
    config = yaml.safe_load(Path(options.config).read_text(encoding="utf-8"))
    low, high = (int(n) for n in options.layouts.split("-"))
    if "practice" in config:   # per-task practice: the task's own library, on the layout group it practises on
        allowed, held_out = config["practice"]["tasks"], []
        profiles = [options.task]
        group = eval_seed_of((config["practice"].get("corpora") or PRACTICE_CORPORA)["learn"])
    else:
        split = splits.load_split(ROOT / config["split"])
        allowed, held_out, profiles, group = split.train, list(split.held_out), split.train, 0
    if options.task not in allowed or not low <= options.layout <= high:
        raise SystemExit(f"tries are limited to practised tasks and practice layouts {options.layouts}")
    problems = check(options.library, profiles, held_out)
    if problems:
        raise SystemExit("fix the library first: " + "; ".join(problems))
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    done = sorted(p for p in out.iterdir() if p.is_dir())
    if len(done) >= options.max_tries:
        raise SystemExit(f"all {options.max_tries} simulator tries of this review are used")
    programs = [p.strip() for p in Path(options.program).read_text(encoding="utf-8").split("# ---") if p.strip()]
    chat = config["backend"]["router"]
    config["backend"]["vision"] = {key: chat[key] for key in ("base_url", "model", "extra_body") if key in chat}
    config["backend"]["router"] = {"kind": "scripted", "calls": [
        {"tool": "run_program", "args": {"code": program}} for program in programs]}
    config["backend"]["max_calls"] = len(programs) + 1
    folder = out / f"{len(done) + 1:03d}"
    result = _backend(config).run_one(options.task, group, options.layout, Path(options.library).resolve(), folder)
    episode = json.loads((folder / "episode.json").read_text(encoding="utf-8"))
    print(f"try {len(done) + 1} of {options.max_tries}: task success {result.success}, score {result.score}, "
          f"{episode['steps']} control steps, outcome: {episode['outcome']}")
    for number, line in enumerate((folder / "router.jsonl").read_text(encoding="utf-8").splitlines(), 1):
        answer = json.loads(line).get("result") or {}
        print(f"program {number}: ok {answer.get('ok')} | {answer.get('why')}")
        for call in (answer.get("measured") or {}).get("calls", []):
            print(f"  {call['skill']}({json.dumps(call['args'])}) -> ok {call['ok']} "
                  f"{json.dumps(call['measured'], default=str)[:400]} | {call['why']}")
        for text in (answer.get("measured") or {}).get("printed", []):
            print(f"  printed: {text}")
    print(f"record: {folder}")


if __name__ == "__main__":
    main()
