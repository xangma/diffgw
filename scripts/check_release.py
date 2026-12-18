"""Validate a diffGW distribution pair and optionally its GitHub publication event."""

import argparse
from email import message_from_bytes
import json
import os
from pathlib import Path
import tarfile
import zipfile

from packaging.version import Version


def distribution_version(directory):
    """Require exactly the wheel and sdist for one canonical version of diffGW."""
    wheels = list(directory.glob("*.whl"))
    if len(wheels) != 1:
        raise ValueError("Expected exactly one wheel")
    with zipfile.ZipFile(wheels[0]) as wheel:
        [metadata_path] = [p for p in wheel.namelist() if p.endswith(".dist-info/METADATA")]
        metadata = message_from_bytes(wheel.read(metadata_path))
    version = Version(metadata["Version"] or "")
    stem = f"diffgw-{version}"
    sdist = directory / f"{stem}.tar.gz"
    expected = {directory / f"{stem}-py3-none-any.whl", sdist}
    if (set(directory.iterdir()) != expected or metadata_path != f"{stem}.dist-info/METADATA"
            or any(path.is_symlink() or not path.is_file() for path in expected)):
        raise ValueError(f"Expected only the {stem} wheel and sdist")

    with tarfile.open(sdist, "r:gz") as archive:
        source = message_from_bytes(archive.extractfile(f"{stem}/PKG-INFO").read())
    for headers in (metadata, source):
        if headers.get_all("Name") != ["diffgw"] or headers.get_all("Version") != [str(version)]:
            raise ValueError("Distribution name or version mismatch")
    return version


def check_event(version, event, ref, payload):
    """Keep manual TestPyPI dispatches separate from published GitHub releases."""
    if event == "workflow_dispatch" and ref == "refs/heads/main":
        return
    if event != "release" or payload.get("action") != "published":
        raise ValueError("Expected a published release or a manual run on main")
    release = payload["release"]
    tag = f"v{version}"
    if ref != f"refs/tags/{tag}" or release.get("tag_name") != tag:
        raise ValueError(f"Both the Git ref and the release must identify {tag}")
    if release.get("draft") is not False or release.get("prerelease") is not version.is_prerelease:
        raise ValueError(f"Expected draft=false and prerelease={version.is_prerelease} for {tag}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--github-event", action="store_true", help="require a matching GitHub event")
    args = parser.parse_args()
    version = distribution_version(args.directory)
    if args.github_event:
        check_event(version, os.environ["GITHUB_EVENT_NAME"], os.environ["GITHUB_REF"],
                    json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text()))
    print(version)


if __name__ == "__main__":
    main()
