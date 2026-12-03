"""Verify a downloaded RoboDojo Assets folder against the HF tree metadata of one revision.

Checks every file listed at the revision: present, same size, and same SHA-256 for LFS files (git blob
files are size-checked). Fails closed: any missing or mismatched file, or an unreadable listing, exits non-zero.
Usage: python tools/verify_assets.py --root C:/AI/datasets/RoboDojo-assets-35ab585 [--revision ...]
"""
import argparse
import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

REVISION = "35ab585879d4fa4349b752923c2575ae8e4be599"


def listing(revision):
    url = f"https://huggingface.co/api/datasets/RoboDojo-Benchmark/RoboDojo/tree/{revision}/Assets?recursive=true"
    while url:
        with urllib.request.urlopen(url, timeout=120) as response:
            items = json.load(response)
            link = response.headers.get("Link", "")
        yield from (item for item in items if item["type"] == "file")
        match = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = match.group(1) if match else None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--revision", default=REVISION)
    args = parser.parse_args()
    root = Path(args.root)
    checked, problems = 0, []
    for item in listing(args.revision):
        path = root / item["path"]
        lfs = item.get("lfs")
        size = lfs["size"] if lfs else item["size"]
        checked += 1
        if not path.is_file():
            problems.append(f"missing {item['path']}")
        elif path.stat().st_size != size:
            problems.append(f"size {item['path']}: {path.stat().st_size} != {size}")
        elif lfs and sha256(path) != lfs["oid"]:
            problems.append(f"sha256 {item['path']}")
    if checked == 0:
        print("INSUFFICIENT_DATA: empty listing")
        return 2
    print(json.dumps({"revision": args.revision, "files_checked": checked, "problems": len(problems),
                      "first_problems": problems[:20]}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
