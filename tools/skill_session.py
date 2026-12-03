"""Run a Python script against the robot inside one real native episode (skill debugging, no router).

The script sees: robot, skills (name -> function, from --library), out (dict saved to session.json),
save(tag) (writes head and wrist PNGs), EpisodeEnded.
Usage: python tools/skill_session.py --config config/native-qwen9b.local.yaml --task general_pickup \
           --layout 0 --script my_cell.py --out runs/sessions/x [--corpus robodojo-seed0] [--library library]
"""
import argparse
import json
from pathlib import Path
import traceback

import yaml

from rsl.backends import eval_seed_of
from rsl.cli import _backend
from rsl.native.images import png_bytes
from rsl.native.program import load_skills
from rsl.native.robot import EpisodeEnded, Robot
from rsl.native.sim import Simulator


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--corpus", default="robodojo-seed0")
    parser.add_argument("--library", default="library")
    parser.add_argument("--script", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    backend = _backend(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    out_dir = Path(args.out).resolve()
    code = Path(args.script).read_text(encoding="utf-8")
    out = {}
    with Simulator(task=args.task, eval_seed=eval_seed_of(args.corpus), output=out_dir, **backend.simulator) as sim:
        reset = sim.reset(args.layout)
        robot = Robot(sim.rpc, reset["episode_id"], vlm=backend.make_vision())

        def save(tag):
            for name, image in robot.images().items():
                (out_dir / f"{tag}_{name}.png").write_bytes(png_bytes(image))

        out["instruction"] = robot.instruction
        try:
            exec(compile(code, args.script, "exec"), {"robot": robot, "skills": load_skills(Path(args.library).resolve()),
                                                       "out": out, "save": save, "EpisodeEnded": EpisodeEnded})
        except EpisodeEnded as ended:
            out["episode_ended"] = str(ended)
        except Exception:  # noqa: BLE001 - keep the session record for debugging
            out["error"] = traceback.format_exc()
        out.update(step=robot.step_id, success=robot.success, ended=robot.ended)
        if not robot.ended:
            sim.finish("skill_session", robot.step_id)
    out["native"] = sim.outcome()
    (out_dir / "session.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
