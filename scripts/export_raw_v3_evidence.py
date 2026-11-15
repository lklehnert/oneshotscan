"""Publish bounded numerical evidence and the requested fold example, not models/data."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


KINDS = ("learning", "residual", "robust", "projective")
MAXIMUM_BYTES = 128 * 1024**2


def digest(data):
    return hashlib.sha256(data).hexdigest()


def exportable_prediction(relative):
    """Coordinate maps for all cases, RGB only for the user-named development case."""
    path = PurePosixPath(relative)
    if path.is_absolute() or ".." in path.parts or len(path.parts) != 4:
        raise ValueError("Unexpected frozen artifact path")

    if path.parts[0] not in {"uvdoc", "native", "warpdoc"}:
        raise ValueError("Unexpected frozen dataset")

    if path.name == "backward-map.npz":
        return True

    return path.parts[:2] == ("warpdoc", "fold-0001") and path.name in {
        "scan.png",
        "valid.png",
        "diagnostics.json",
    }


class EvidenceExport:
    def __init__(self, output):
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.files = {}
        self.total_bytes = 0

    def copy(self, source, relative, expected=None):
        source = Path(source)
        relative = PurePosixPath(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Export path escapes the new evidence directory")

        if source.suffix not in {".json", ".npz", ".png", ".md", ".log"}:
            raise ValueError("Models, corpora and arbitrary files cannot be exported")

        if str(relative) in self.files:
            raise ValueError("Duplicate evidence destination")

        size = source.stat().st_size
        if size + self.total_bytes > MAXIMUM_BYTES:
            raise ValueError("Evidence exceeds the fixed 128 MiB export bound")

        data = source.read_bytes()
        actual = digest(data)
        if expected is not None and actual != expected:
            raise ValueError("Frozen evidence changed before export")

        destination = self.output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)

        self.files[str(relative)] = {
            "source": str(source),
            "sha256": actual,
            "bytes": len(data),
        }
        self.total_bytes += len(data)

    def regression(self, kind):
        root = Path("artifacts") / f"raw-v3-{kind}"
        archive = root / "regression-v1"
        freeze_path = archive / "freeze.json"
        freeze = json.loads(freeze_path.read_text())
        audit_path = root / "parent-regression-audit.json"
        audit = json.loads(audit_path.read_text())
        if (
            not freeze["complete"]
            or freeze["references_opened"]
            or len(freeze["per_sample"]) != 65
            or not audit["complete"]
            or audit["captures"] != 65
            or audit["freeze_sha256"] != digest(freeze_path.read_bytes())
            or audit["scores_sha256"]
            != digest((archive / "scores/report.json").read_bytes())
        ):
            raise ValueError(
                "A completed independently audited all65 archive is required"
            )

        self.copy(freeze_path, f"{kind}/freeze.json")
        self.copy(audit_path, f"{kind}/audit.json")
        for path in sorted((archive / "scores").iterdir()):
            if path.suffix in {".json", ".npz"}:
                self.copy(path, f"{kind}/scores/{path.name}")

        for relative, expected in freeze["files_sha256"].items():
            if relative == "protocol.md":
                self.copy(archive / relative, f"{kind}/protocol.md", expected)
            elif exportable_prediction(relative):
                self.copy(archive / relative, f"{kind}/{relative}", expected)

    def finish(self):
        manifest = {
            "schema": "oneshotscan-v3-research-evidence-v1",
            "scope": "Consumed development/regression; no independent or visual success claim",
            "omitted": "Weights, training corpora, source photos, previews except fold-0001",
            "bytes": self.total_bytes,
            "files": self.files,
        }
        (self.output / "manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export = EvidenceExport(args.output)
    for kind in KINDS:
        export.regression(kind)

    for kind, run in (
        ("learning", "head-v1"),
        ("learning", "full-v1"),
        ("residual", "run-2000"),
        ("robust", "perspective-teacher-v1"),
    ):
        root = Path("artifacts") / f"raw-v3-{kind}" / run
        for path in sorted(root.glob("*.json")):
            export.copy(path, f"{kind}/training/{run}/{path.name}")

        for path in sorted(root.glob("development-*/*.json")):
            export.copy(path, f"{kind}/training/{run}/{path.relative_to(root)}")

    for directory, filenames in (
        ("raw-v3-error-diagnosis", ("report.json",)),
        ("raw-v3-physical", ("parent-audit.json",)),
        ("raw-v3-doctr-plus", ("availability.json", "parent-provenance-audit.json")),
        ("raw-v3-robust", ("development-audit.json",)),
        ("raw-v3-residual", ("audit-cuda.json", "parent-selection.json")),
    ):
        for filename in filenames:
            export.copy(
                Path("artifacts") / directory / filename, f"{directory}/{filename}"
            )

    export.copy(Path("artifacts/raw-v3-final-targeted-tests.log"), "targeted-tests.log")
    export.finish()
    print(f"Exported {len(export.files)} files / {export.total_bytes} bytes")


if __name__ == "__main__":
    main()
