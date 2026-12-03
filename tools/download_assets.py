"""Download the RoboDojo Assets folder at one pinned dataset revision (public HF dataset).

Default revision 35ab585879d4fa4349b752923c2575ae8e4be599 (2026-11-04) is the last asset state before the
2026-12-01 "Verified" release and matches RoboDojo code f57e163 (2026-10-21).
Usage: python tools/download_assets.py --dest C:/AI/datasets/RoboDojo-assets-35ab585
"""
import argparse

from huggingface_hub import snapshot_download

REVISION = "35ab585879d4fa4349b752923c2575ae8e4be599"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", required=True)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    path = snapshot_download(repo_id="RoboDojo-Benchmark/RoboDojo", repo_type="dataset", revision=args.revision,
                             allow_patterns=["Assets/**"], local_dir=args.dest, max_workers=args.workers)
    print(f"DOWNLOADED {args.revision} -> {path}")


if __name__ == "__main__":
    main()
