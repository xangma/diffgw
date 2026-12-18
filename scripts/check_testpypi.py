"""Fetch the two diffGW release files from TestPyPI and verify the exact bytes."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from urllib.error import HTTPError
from urllib.request import urlopen


def release_files(version, names):
    """Allow time for both files to appear after the upload."""
    url = f"https://test.pypi.org/pypi/diffgw/{version}/json"
    for delay in (0, 2, 4, 8, 16, 30):
        time.sleep(delay)
        try:
            with urlopen(url, timeout=30) as response:
                release = json.load(response)
        except HTTPError as exc:
            if exc.code != 404:
                raise
            continue
        files = {entry["filename"]: entry for entry in release["urls"]}
        if names <= files.keys():
            if names != files.keys() or any(entry["yanked"] for entry in files.values()):
                raise ValueError("Unexpected or yanked TestPyPI files")
            return files
    raise RuntimeError(f"Both distribution files did not appear at {url}")


def verify(dist, output):
    # The build job has already checked distribution metadata. Only accept
    # filenames from that local pair, never paths supplied by the index.
    [wheel] = dist.glob("*.whl")
    match = re.fullmatch(r"diffgw-([a-zA-Z0-9.]+)-py3-none-any\.whl", wheel.name)
    if not match:
        raise ValueError(f"Unexpected wheel: {wheel.name}")
    version = match[1]
    names = {wheel.name, f"diffgw-{version}.tar.gz"}
    if names != {path.name for path in dist.iterdir()}:
        raise ValueError("Expected only the matching diffGW wheel and source distribution")
    files = release_files(version, names)
    verified = {}
    for name in sorted(names):
        local = dist / name
        expected = sha256(local.read_bytes()).hexdigest()
        entry = files[name]
        if entry["digests"]["sha256"] != expected:
            raise ValueError(f"TestPyPI digest differs from local build: {name}")
        url = entry["url"]
        if not url.startswith("https://test-files.pythonhosted.org/"):
            raise ValueError("Expected a TestPyPI file URL")
        with urlopen(url, timeout=60) as response:
            data = response.read(local.stat().st_size + 1)
        if sha256(data).hexdigest() != expected:
            raise ValueError(f"Downloaded file differs from local build: {name}")
        print(f"{expected}  {name}")
        verified[name] = data

    output.mkdir()
    for name, data in verified.items():
        (output / name).write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dist", type=Path, help="Original, checked distribution directory")
    parser.add_argument("output", type=Path, help="New directory for the two verified downloads")
    args = parser.parse_args()
    verify(args.dist, args.output)
