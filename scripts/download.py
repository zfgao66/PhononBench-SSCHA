"""Download and verify PhononBench-SSCHA v1.0.0 with the Python standard library."""

import argparse
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://github.com/zfgao66/PhononBench-SSCHA/releases/download/v1.0.0/"
BLOCK = 1024 * 1024


def load_manifest():
    doc = json.loads((ROOT / "data-manifest.json").read_text(encoding="utf-8"))
    entries = {}
    for item in doc["archives"]:
        name = item["name"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+\.zip", name) or name in entries:
            raise ValueError(f"Invalid archive name {name}")
        if item["url"] != BASE + name or not re.fullmatch(
            "[0-9a-f]{64}", item["sha256"]
        ):
            raise ValueError(f"Invalid URL or hash for {name}")
        entries[name] = item
    return doc["groups"], entries


def verify_file(path, item):
    if path.stat().st_size != item["bytes"]:
        raise ValueError(f"{item['name']} has a different size")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    if digest.hexdigest() != item["sha256"]:
        raise ValueError(f"{item['name']} failed SHA-256 verification")


def fetch(item, folder, check_only):
    target = folder / item["name"]
    if target.is_file() or check_only:
        verify_file(target, item)
        print("Verified", target.name, flush=True)
        return
    folder.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {target.name} ({item['bytes'] / BLOCK:.1f} MiB)", flush=True)
    request = Request(item["url"], headers={"User-Agent": "PhononBench-SSCHA/1.0.0"})
    partial = None
    try:
        with urlopen(request, timeout=120) as response:
            if response.status != 200 or not response.url.startswith("https://"):
                raise ValueError(f"Unexpected response for {target.name}")
            with tempfile.NamedTemporaryFile(
                dir=folder, suffix=".part", delete=False
            ) as out:
                partial = Path(out.name)
                while block := response.read(BLOCK):
                    if out.write(block) != len(block) or out.tell() > item["bytes"]:
                        raise ValueError(f"Unexpected length for {target.name}")
        verify_file(partial, item)
        if target.exists():
            verify_file(target, item)
        else:
            partial.replace(target)
        print("Verified", target.name, flush=True)
    finally:
        if partial is not None:
            partial.unlink(missing_ok=True)


def main():
    groups, entries = load_manifest()
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument(
        "--list", action="store_true", help="List groups and sizes without downloading"
    )
    select.add_argument(
        "--group",
        action="append",
        choices=sorted(groups),
        help="Repeat for multiple groups. Default is core",
    )
    select.add_argument(
        "--file",
        action="append",
        choices=sorted(entries),
        help="Download a specific archive",
    )
    select.add_argument("--all", action="store_true", help="Select all 24 archives")
    parser.add_argument(
        "--dir", type=Path, default=ROOT / "downloads", help="Destination directory"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify local copies without network access",
    )
    args = parser.parse_args()
    if args.list:
        for label, names in groups.items():
            size = sum(entries[name]["bytes"] for name in names)
            print(f"{label:12} {size / BLOCK:7.1f} MiB   {', '.join(names)}")
        return
    if args.all:
        names = list(entries)
    elif args.file:
        names = args.file
    else:
        names = [name for group in args.group or ["core"] for name in groups[group]]
    for name in dict.fromkeys(names):
        fetch(entries[name], args.dir, args.check)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, URLError) as problem:
        sys.exit(str(problem))
