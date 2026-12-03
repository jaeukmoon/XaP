"""Ask the router for one decision on a recorded observation, without a simulator.

Usage: python tools/router_probe.py --config config/native.local.yaml --task stack_blocks \
           --observation runs/.../observations/000000.npz [--library library]
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import yaml

from rsl.cli import _backend
from rsl.native.program import png_bytes, prompt_parts, turn_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--observation", required=True)
    parser.add_argument("--library", default="library")
    parser.add_argument("--camera", default="cam_high")
    args = parser.parse_args()
    backend = _backend(yaml.safe_load(Path(args.config).read_text(encoding="utf-8")))
    router = backend.make_router()
    _, _, note, system = prompt_parts(args.library, args.task)
    with np.load(args.observation) as obs:
        turn = turn_text(str(obs["instruction"]), note, int(obs["remaining_steps"]), "Start of the episode.")
        image = png_bytes(obs[args.camera])
    clock = time.perf_counter()
    call = router.decide(system, turn, image)
    print(json.dumps({"decision": call, "seconds": round(time.perf_counter() - clock, 2), "turn": turn}, indent=2))


if __name__ == "__main__":
    main()
