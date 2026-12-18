"""Release integrity checks use a simulated index and never publish."""

from hashlib import sha256
from io import BytesIO
import json
from urllib.error import HTTPError

import pytest

from scripts import check_testpypi


@pytest.fixture
def pair(tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    files = []
    for suffix in ("-py3-none-any.whl", ".tar.gz"):
        name = "diffgw-0.1.0rc1" + suffix
        (dist / name).write_bytes(name.encode())
        files.append(dict(filename=name, yanked=False, digests={"sha256": sha256(name.encode()).hexdigest()},
                          url="https://test-files.pythonhosted.org/packages/" + name))
    return dist, tmp_path / "downloaded", files


def test_download_both_after_index_delay(pair, monkeypatch):
    dist, output, files = pair
    index = "https://test.pypi.org/pypi/diffgw/0.1.0rc1/json"
    replies = iter([None, files[:1], files])

    def open_url(url, timeout):
        if url == index:
            entries = next(replies)
            if entries is None:
                raise HTTPError(url, 404, "Missing", None, None)
            return BytesIO(json.dumps({"urls": entries}).encode())
        assert url in {entry["url"] for entry in files}
        return BytesIO(url.split("/")[-1].encode())

    monkeypatch.setattr(check_testpypi, "urlopen", open_url)
    monkeypatch.setattr(check_testpypi.time, "sleep", lambda _: None)
    check_testpypi.verify(dist, output)
    assert sorted(p.read_bytes() for p in output.iterdir()) == sorted(p.read_bytes() for p in dist.iterdir())


@pytest.mark.parametrize("fault", ["digest", "content", "host", "yanked", "unexpected"])
def test_reject_unverified_pair(pair, monkeypatch, fault):
    dist, output, files = pair
    if fault == "digest":
        files[1]["digests"]["sha256"] = "0" * 64
    elif fault == "host":
        files[1]["url"] = "https://files.pythonhosted.org/source.tar.gz"
    elif fault == "yanked":
        files[0]["yanked"] = True
    elif fault == "unexpected":
        files.append({"filename": "../extra.whl"})

    def open_url(url, timeout):
        if url.endswith("/json"):
            return BytesIO(json.dumps({"urls": files}).encode())
        if fault == "content" and url.endswith(".tar.gz"):
            return BytesIO(b"different archive")
        return BytesIO(url.split("/")[-1].encode())

    monkeypatch.setattr(check_testpypi, "urlopen", open_url)
    with pytest.raises(ValueError):
        check_testpypi.verify(dist, output)
    assert not output.exists()
