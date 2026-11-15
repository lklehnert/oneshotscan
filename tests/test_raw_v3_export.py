from pathlib import Path

import pytest

from scripts.export_raw_v3_evidence import EvidenceExport, digest, exportable_prediction


def test_prediction_export_includes_all_maps_but_only_named_case_texture():
    assert exportable_prediction("uvdoc/00001/robust-fast/backward-map.npz")
    assert exportable_prediction("warpdoc/fold-0001/robust-fast/scan.png")
    assert not exportable_prediction("uvdoc/00001/robust-fast/scan.png")
    assert not exportable_prediction("warpdoc/fold-0000/robust-fast/scan.png")


@pytest.mark.parametrize("path", ["/outside/a/b/c", "a/../b/c", "models/x/a/b"])
def test_export_rejects_unexpected_artifact_paths(path):
    with pytest.raises(ValueError):
        exportable_prediction(path)


def test_export_checks_content_and_never_overwrites(tmp_path):
    source = tmp_path / "source.json"
    source.write_text('{"complete": true}')
    output = tmp_path / "export"
    export = EvidenceExport(output)
    export.copy(source, "report.json", digest(source.read_bytes()))
    assert (output / "report.json").read_bytes() == source.read_bytes()
    with pytest.raises(ValueError, match="Duplicate"):
        export.copy(source, "report.json")

    with pytest.raises(ValueError, match="changed"):
        export.copy(source, "changed.json", "0" * 64)

    with pytest.raises(FileExistsError):
        EvidenceExport(output)


def test_export_refuses_weights_and_escaping_paths(tmp_path):
    export = EvidenceExport(tmp_path / "export")
    model = tmp_path / "weights.pt"
    model.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="Models"):
        export.copy(model, "weights.pt")

    with pytest.raises(ValueError, match="escapes"):
        export.copy(Path("unused.json"), "../outside.json")
