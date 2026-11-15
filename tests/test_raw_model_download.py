import hashlib
import importlib.util
import io
from pathlib import Path

import pytest


def downloader(filename="download_raw_model.py"):
    path = Path(__file__).resolve().parents[1] / "scripts" / filename
    spec = importlib.util.spec_from_file_location("raw_download", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_verified_download_atomic_publish_and_offline_reuse(monkeypatch, tmp_path):
    module = downloader()
    payload = b"model fixture"
    monkeypatch.setattr(module, "SHA256", hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(module, "SIZE", len(payload))
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: io.BytesIO(payload))
    path = tmp_path / "model.pkl"
    module.download(path)
    assert path.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: pytest.fail("offline reuse"))
    module.download(path)
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="refusing to overwrite"):
        module.download(path)
    assert path.read_bytes() == b"different"


@pytest.mark.parametrize("payload", [b"x", b"x" * 30])
def test_corrupt_or_oversized_download_leaves_no_model(monkeypatch, tmp_path, payload):
    module = downloader()
    monkeypatch.setattr(module, "SIZE", 10)
    monkeypatch.setattr(module, "urlopen", lambda *a, **k: io.BytesIO(payload))
    with pytest.raises(ValueError):
        module.download(tmp_path / "model.pkl")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "payload", [b"fixture", b"fixturE", b"bad", b"fixture-too-long"]
)
def test_optional_geometry_assets_are_bounded_atomic_and_hash_checked(
    monkeypatch, tmp_path, payload
):
    module = downloader("download_docres_models.py")
    expected = b"fixture"
    models = {
        "asset.pkl": (
            "pinned/asset",
            len(expected),
            hashlib.sha256(expected).hexdigest(),
        )
    }
    requests = []

    def open_asset(url, **kwargs):
        requests.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(module, "urlopen", open_asset)
    if payload != expected:
        with pytest.raises(ValueError):
            module.download(
                tmp_path, "asset.pkl", models=models, base="https://example.invalid/"
            )
        assert list(tmp_path.iterdir()) == []
    else:
        module.download(
            tmp_path, "asset.pkl", models=models, base="https://example.invalid/"
        )
        assert (tmp_path / "asset.pkl").read_bytes() == expected
        module.download(
            tmp_path, "asset.pkl", models=models, base="https://example.invalid/"
        )
        assert len(requests) == 1
        (tmp_path / "asset.pkl").write_bytes(b"pre-existing different weights")
        with pytest.raises(ValueError, match="Refusing to replace"):
            module.download(
                tmp_path, "asset.pkl", models=models, base="https://example.invalid/"
            )
        assert len(requests) == 1
    assert requests[0] == "https://example.invalid/pinned/asset"
