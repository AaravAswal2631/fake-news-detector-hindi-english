"""Download the datasets and record a fingerprint (SHA-256) of every file.

Run with:  python -m fnd.data.download [source ...] [--force]

Files go to data/raw/<source>/. Nothing is executed or unpacked here: archives
are only read later, in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fnd.config import PROJECT_ROOT, project_path
from fnd.data.sources import SOURCES, Source

USER_AGENT = "fake-news-detector-student-project/0.1"
MANIFEST = PROJECT_ROOT / "data" / "manifest.json"
CHUNK = 1024 * 1024
ATTEMPTS = 3


def sha256_of(path: Path) -> str:
    """Return the SHA-256 fingerprint of a file (reads it in 1 MB pieces)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 120) -> dict[str, Any]:
    """Download `url` to `dest` and return facts about it.

    The data goes to a temporary `.part` file first and is renamed only when the
    whole file has arrived and its size matches what the server announced.
    """
    if not url.startswith(("https://", "file://")):
        raise ValueError(f"Refusing non-HTTPS URL: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    last_error: Exception | None = None
    for attempt in range(1, ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=timeout) as response, open(part, "wb") as out:
                announced = response.headers.get("Content-Length")
                written = 0
                while chunk := response.read(CHUNK):
                    out.write(chunk)
                    written += len(chunk)
            if announced is not None and int(announced) != written:
                raise OSError(f"Incomplete download: got {written} of {announced} bytes")
            part.replace(dest)
            return {"bytes": written, "last_modified": response.headers.get("Last-Modified")}
        except (urllib.error.URLError, OSError) as error:
            last_error = error
            part.unlink(missing_ok=True)
            if attempt < ATTEMPTS:
                time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download {url}: {last_error}")


def load_manifest(path: Path = MANIFEST) -> dict[str, Any]:
    """Read the manifest (an empty one if it does not exist yet)."""
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def fetch_source(source: Source, raw_dir: Path, manifest: dict[str, Any], force: bool = False) -> None:
    """Download every file of `source` that is missing; verify the ones that exist."""
    for name, url in source.files.items():
        dest = raw_dir / source.key / name
        entry = manifest.setdefault(source.key, {}).get(name)
        if dest.exists() and not force:
            actual = sha256_of(dest)
            if entry and entry["sha256"] != actual:
                raise RuntimeError(
                    f"{dest} differs from the fingerprint in data/manifest.json. "
                    "Re-run with --force to replace it."
                )
            if not entry:  # file was placed by hand: record it
                manifest[source.key][name] = {"url": url, "bytes": dest.stat().st_size, "sha256": actual, "adopted": True}
            print(f"  have  {source.key}/{name}")
            continue
        print(f"  fetch {source.key}/{name} ...", end=" ", flush=True)
        facts = download_file(url, dest)
        manifest[source.key][name] = {
            "url": url,
            "bytes": facts["bytes"],
            "sha256": sha256_of(dest),
            "downloaded_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
            "server_last_modified": facts["last_modified"],
            "pinned_version": source.pinned,
        }
        print(f"{facts['bytes'] / 1e6:.1f} MB")


def main(argv: list[str] | None = None) -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", nargs="*", help=f"any of: {', '.join(SOURCES)} (default: all)")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args(argv)
    unknown = [s for s in args.sources if s not in SOURCES]
    if unknown:
        sys.exit(f"Unknown source(s): {unknown}")

    raw_dir = project_path("raw")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    try:
        for key in args.sources or SOURCES:
            print(f"{key}: {SOURCES[key].title}")
            fetch_source(SOURCES[key], raw_dir, manifest, args.force)
    finally:  # save progress even if one download fails
        MANIFEST.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Fingerprints saved to {MANIFEST.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
