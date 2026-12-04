"""Score frozen pickup libraries on the same five dustbin layouts."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rsl.cli import _backend
from rsl.library import version
from rsl.native.program import load_skills, tool_table
from rsl.readiness_campaign import read, run_case, run_lock, write

TASK = "put_bottles_into_dustbin"
VERSIONS = {"untrained": "a82828565b6b", "sol-repeated-pickup": "cadef3749dac",
            "sol-regrasp": "f910b59c8ff6", "historical-pickup": "fa220f061653"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--version", choices=VERSIONS, help="Score just one version")
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.runtime.read_bytes())["backend"]
    router = cfg["router"]
    if (cfg["kind"] != "native" or router["kind"] != "chat" or router["temperature"] != 0
            or cfg["max_calls"] != 12 or not cfg["hold_to_deadline"] or not cfg["record_practice_views"]):
        raise ValueError("Expected native chat, temperature 0, 12 decisions, terminal hold and review images")
    sim = cfg["simulator"]
    for path in ("python", "source", "bridge_source"):
        if not Path(sim[path]).exists():
            raise FileNotFoundError(sim[path])
    with urllib.request.urlopen(router["base_url"].removesuffix("/v1") + "/props", timeout=10) as response:
        model = Path(json.load(response)["model_path"]).name
    if model != "Qwen3.5-9B-Q8_0.gguf":
        raise ValueError(f"Unexpected checkpoint: {model}")
    names = [args.version] if args.version else list(VERSIONS)
    libs = {n: ROOT / "bundles/pickup" / n for n in names}
    for n, lib in libs.items():
        if version(lib) != VERSIONS[n] or (lib/"tasks"/TASK).exists():
            raise ValueError(f"Invalid frozen workspace: {n}")
        print(n, version(lib), len(tool_table(lib, TASK, load_skills(lib))[1]), "tools", flush=True)
    order = [(j, names[(j+i) % len(names)]) for j in range(5) for i in range(len(names))]
    if args.preflight_only:
        print(f"Ready for {len(order)} scheduled episodes", flush=True)
        return
    backend = _backend({"backend": cfg})
    root = args.out.resolve()
    with run_lock(root):
        signature = dict(runtime=cfg, versions={n: VERSIONS[n] for n in names}, task=TASK,
                         layout_order=[list(x) for x in order], eval_seed=0)
        manifest = root/"manifest.json"
        if manifest.exists() and read(manifest) != signature:
            raise ValueError("Resume manifest mismatch")
        write(manifest, signature)
        rows = []
        for j, n in order:
            row = run_case(backend, libs[n], root/n/f"layout_{j}", TASK, j)
            meta = read(Path(row["trace"])/"experiment_metadata.json")
            if row["episode_id"] in {r["episode_id"] for r in rows}:
                raise ValueError("Duplicate episode ID")
            rows.append(dict(version=n, layout=j, success=row["success"], score=row["score"],
                             steps=row["steps"], episode_id=row["episode_id"],
                             router_requests=meta["router_http"]["requests"],
                             vision_requests=meta["vision_http"]["requests"], seconds=meta["elapsed_s"]))
            write(root/"scores.json", rows)
            print(f"{len(rows)}/{len(order)} {n} layout={j} score={row['score']}", flush=True)

if __name__ == "__main__":
    main()
