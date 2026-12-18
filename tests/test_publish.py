"""Exercise the publication gate without uploading or installing packages."""

from io import BytesIO
import tarfile
import zipfile

from packaging.version import Version
import pytest

from scripts.check_release import check_event, distribution_version


RC = Version("0.1.0rc1")
TAG = f"v{RC}"


def release(tag=TAG, prerelease=True):
    return {"action": "published", "release": {"tag_name": tag, "draft": False, "prerelease": prerelease}}


@pytest.mark.parametrize("version", [RC, Version("0.1.0"), Version("0.2.0b1")])
def test_exact_tag_and_prerelease_flag(version):
    tag = f"v{version}"
    ref = f"refs/tags/{tag}"
    check_event(version, "release", ref, release(tag, version.is_prerelease))
    with pytest.raises(ValueError):
        check_event(version, "release", ref, release(tag, not version.is_prerelease))


@pytest.mark.parametrize("event,ref,payload", [
    ("push", f"refs/tags/{TAG}", release()),
    ("release", "refs/heads/main", release()),
    ("release", "refs/tags/v0.1.0", release()),
    ("release", f"refs/tags/{TAG}", release("v0.1.0")),
    ("release", f"refs/tags/{TAG}", release("v0.1.0-rc.1")),
    ("release", f"refs/tags/{TAG}", dict(release(), action="created")),
    ("release", f"refs/tags/{TAG}", dict(release(), release=dict(release()["release"], draft=True))),
    ("workflow_dispatch", f"refs/tags/{TAG}", {}),
    ("workflow_dispatch", "refs/heads/other", {}),
])
def test_unsafe_event_never_publishes(event, ref, payload):
    with pytest.raises(ValueError):
        check_event(RC, event, ref, payload)


def test_manual_run_on_main():
    check_event(RC, "workflow_dispatch", "refs/heads/main", {})


def write_pair(directory, *, project="diffgw", version=RC, source_version=RC):
    stem = f"diffgw-{RC}"
    with zipfile.ZipFile(directory / f"{stem}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"{stem}.dist-info/METADATA", f"Name: {project}\nVersion: {version}\n")
    with tarfile.open(directory / f"{stem}.tar.gz", "w:gz") as source:
        info = tarfile.TarInfo(f"{stem}/PKG-INFO")
        data = f"Name: diffgw\nVersion: {source_version}\n".encode()
        info.size = len(data)
        source.addfile(info, BytesIO(data))


def test_only_checked_distributions_may_be_uploaded(tmp_path):
    write_pair(tmp_path)
    assert distribution_version(tmp_path) == RC
    (tmp_path / "stale.tar.gz").touch()
    with pytest.raises(ValueError):
        distribution_version(tmp_path)


@pytest.mark.parametrize("overrides", [
    {"project": "other"}, {"version": "0.1.0"}, {"source_version": "0.1.0"}, {"version": "0.1.0-rc.1"},
])
def test_artifact_metadata_must_agree_with_filenames(tmp_path, overrides):
    write_pair(tmp_path, **overrides)
    with pytest.raises(ValueError):
        distribution_version(tmp_path)
