"""Download and verify PhononBench-SSCHA v1.0.0 with the Python standard library."""

import argparse
import hashlib
import json
import re
import sys
import time
from http.client import HTTPException
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlparse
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
    partial = folder / f".{target.name}.{item['sha256'][:12]}.part"
    if partial.is_symlink() or (partial.exists() and not partial.is_file()):
        raise OSError(f"Unsafe partial file for {target.name}")
    total = item["bytes"]
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > total:
        raise ValueError(f"Invalid size. Check partial file {partial}")
    if offset:
        print(f"Resuming at {offset / BLOCK:.1f} MiB", flush=True)
    attempts = 0
    while offset < total:
        end = min(offset + 32 * BLOCK, total) - 1
        request = Request(
            item["url"],
            headers={
                "User-Agent": "PhononBench-SSCHA/1.0.1",
                "Range": f"bytes={offset}-{end}",
                "Accept-Encoding": "identity",
            },
        )
        before = offset
        try:
            with urlopen(request, timeout=120) as response:
                location = urlparse(response.url)
                if location.scheme != "https" or not (
                    location.hostname == "github.com"
                    or (location.hostname or "").endswith(".githubusercontent.com")
                ):
                    raise ValueError(f"Unexpected download host for {target.name}")
                if response.status == 206:
                    span = response.headers.get("Content-Range", "")
                    if span != f"bytes {offset}-{end}/{total}":
                        raise ValueError(f"Unexpected range for {target.name}")
                elif response.status == 200 and offset == 0:
                    end = total - 1
                else:
                    raise ValueError(
                        f"Expected a byte-range response for {target.name}"
                    )
                if (
                    int(response.headers.get("Content-Length", end - offset + 1))
                    != end - offset + 1
                ):
                    raise ValueError(f"Unexpected size for {target.name}")
                with partial.open("ab") as out:
                    if out.tell() != offset:
                        raise OSError(f"The partial file for {target.name} has changed")
                    while offset <= end:
                        block = response.read(min(BLOCK, end + 1 - offset))
                        if not block:
                            break
                        if out.write(block) != len(block):
                            raise OSError(f"Could not write {target.name}")
                        offset += len(block)
        except (URLError, HTTPException, TimeoutError, ConnectionError):
            offset = partial.stat().st_size if partial.exists() else 0
        if offset == before:
            attempts += 1
            if attempts >= 5:
                raise OSError(
                    f"Download interrupted at {offset} bytes. Re-run the command to resume {target.name}."
                )
            time.sleep(2 ** (attempts - 1))
        else:
            attempts = 0
            if total > 32 * BLOCK:
                print(f"  {offset / BLOCK:.1f} / {total / BLOCK:.1f} MiB", flush=True)
    try:
        verify_file(partial, item)
    except ValueError as problem:
        raise ValueError(
            f"{problem}. Inspect or move {partial} before retrying."
        ) from problem
    if target.exists():
        verify_file(target, item)
    else:
        partial.replace(target)
    print("Verified", target.name, flush=True)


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
