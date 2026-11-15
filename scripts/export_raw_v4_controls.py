"""Export bounded negative-control evidence without weights or source corpora."""

import argparse
import json
from pathlib import Path

from oneshotscan.data.io import write_json
from research.raw_v3_learning.predictor import sha256
from scripts.export_raw_v4_localization import CASES


EXPERIMENTS = {
    "orientation": Path("artifacts/raw-v4-orientation/regression-v1"),
    "boundary": Path("artifacts/raw-v4-boundary/regression-v1"),
    "textlines": Path("artifacts/raw-v4-textlines/regression-v3"),
    "geotr-dense": Path("artifacts/raw-v4-geotr/regression-v1"),
    "geotr-coarse": Path("artifacts/raw-v4-geotr/coarse-control/regression-v1"),
    "docgeonet": Path("artifacts/raw-v4-docgeonet/regression-v1"),
}

SUPPLEMENTARY = {
    "geotr-dense/parent-provenance-audit.json": Path(
        "artifacts/raw-v4-geotr/parent-provenance-audit.json"
    ),
    "docgeonet/parent-provenance-audit.json": Path(
        "artifacts/raw-v4-docgeonet/parent-provenance-audit.json"
    ),
    "docgeonet/model-run-audit.json": Path("artifacts/raw-v4-docgeonet/audit.json"),
    "localized-cli-audit.json": Path(
        "artifacts/raw-v4-localization/cli-smoke-audit-v1.json"
    ),
    "tests-targeted-native-cpu.log": Path(
        "artifacts/raw-v4-localization/parent-tests-targeted-native-cpu-v3.log"
    ),
    "tests-docgeonet-native-cpu.log": Path(
        "artifacts/raw-v4-docgeonet/parent-tests.log"
    ),
}


def audited_receipt(source):
    """Use completed full-archive audits; verify copied bytes separately below."""
    receipt = json.loads((source / "freeze.json").read_text())
    if not receipt["complete"] or receipt["references_opened"]:
        raise ValueError(f"Missing reference-free complete freeze: {source}")

    audit_paths = (
        source / "parent-regression-audit.json",
        source / "parent-independent-regression-audit.json",
    )
    audit_path = next((path for path in audit_paths if path.exists()), None)
    if audit_path is None:
        raise ValueError(f"Missing completed independent full-archive audit: {source}")

    audit = json.loads(audit_path.read_text())
    if not audit["complete"] or audit["freeze_sha256"] != sha256(
        source / "freeze.json"
    ):
        raise ValueError(f"Full-archive audit/freeze mismatch: {source}")

    if audit["scores_sha256"] != sha256(source / "scores/report.json"):
        raise ValueError(f"Score bytes changed after the independent audit: {source}")

    return receipt


def export(destination, gallery):
    if destination.exists():
        raise FileExistsError(destination)

    if gallery.exists():
        raise FileExistsError(gallery)

    receipts = {}
    for name, source in EXPERIMENTS.items():
        receipt = audited_receipt(source)
        if len(receipt["per_sample"]) != 65:
            raise ValueError(f"Not a complete65-case experiment: {name}")

        warpdoc_cases = {
            row["id"] for row in receipt["per_sample"] if row["dataset"] == "warpdoc"
        }
        if not set(CASES).issubset(warpdoc_cases):
            raise ValueError(f"Missing user-requested cases: {name}")

        report = json.loads((source / "scores/report.json").read_text())
        if report["freeze_sha256"] != sha256(source / "freeze.json"):
            raise ValueError(f"Score/freeze mismatch: {name}")

        receipts[name] = receipt

    destination.mkdir(parents=True, exist_ok=False)
    copied = {}
    for name, source in EXPERIMENTS.items():
        target = destination / name
        target.mkdir()
        relative_files = {Path("freeze.json"), Path("scores/report.json")}
        for filename in ("protocol.md", "source-freeze.json"):
            if (source / filename).exists():
                relative_files.add(Path(filename))

        relative_files.update(
            path.relative_to(source) for path in source.glob("parent-*.json")
        )
        for row in receipts[name]["per_sample"]:
            if row["dataset"] != "warpdoc" or row["id"] not in CASES:
                continue

            relative = Path("warpdoc") / row["id"]
            relative_files.add(Path("scores") / f"warpdoc-{row['id']}.npz")
            # Preserve the whole already-rendered five-case evidence directory:
            # maps, diagnostics, rejected proposals, source-only masks and PNGs.
            relative_files.update(
                path.relative_to(source)
                for path in (source / relative).rglob("*")
                if path.is_file()
            )

        for relative in sorted(relative_files):
            path = target / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((source / relative).read_bytes())
            digest = sha256(path)
            expected = receipts[name]["files_sha256"].get(str(relative))
            if expected is not None and digest != expected:
                raise ValueError(
                    f"Exported bytes differ from original freeze: {name}/{relative}"
                )

            copied[str(path.relative_to(destination))] = digest

    for relative, source in SUPPLEMENTARY.items():
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.read_bytes())
        copied[relative] = sha256(target)

    write_json(
        destination / "export-manifest.json",
        {
            "complete_export": True,
            "complete_original_freeze_archives": False,
            "scope": "All65 scores/original freeze receipts; maps and lossless scans only for the five requested WarpDoc captures, including rejections",
            "original_freeze_sha256": {
                name: sha256(source / "freeze.json")
                for name, source in EXPERIMENTS.items()
            },
            "copied_original_bytes_sha256": copied,
            "files_sha256": copied,
            "visual_inspection_certified": False,
            "weights_or_source_photograph_corpora_included": False,
            "note": "Original freeze manifests refer to complete local experiments, not complete copies here. Research model license restrictions still apply.",
        },
    )

    rows = {
        row["id"]: row
        for row in receipts["docgeonet"]["per_sample"]
        if row["dataset"] == "warpdoc" and row["id"] in CASES
    }
    lines = [
        "# Anderer Geometrieprior: DocGeoNet, alle fünf Fälle",
        "",
        "**Forschungskontrolle, kein empfohlenes Upgrade.** Alle PNGs sind die",
        "gespeicherten verlustfreien Original-RGB-Abtastungen. Ablehnungen werden",
        "nicht durch scheinbar erfolgreiche Ersatzbilder verdeckt. Positive",
        "Jacobians garantieren weder Papierisolation noch richtige Entzerrung.",
        "",
        "Die zweite DocGeoNet-Spalte richtet ausschließlich die vorhergesagte",
        "Parameterorientierung an einem ebenfalls vorhergesagten UVDoc-Gitter aus;",
        "keine Referenzsuche, keine Koordinatenmischung und kein Texturmodell.",
        "",
        "[Lokalisierungsvergleich](gallery.md) · [Einordnung](../../raw-scanner-v4-research.md)",
        "",
    ]
    for case in CASES:
        row = rows[case]
        prefix = f"../../data/raw-scanner-v4/controls/docgeonet/warpdoc/{case}"
        cells = []
        for name in ("framed", "docgeonet", "docgeonet-uvdoc-chart"):
            failure = row["methods"][name]["failure"]
            cells.append(
                f"Abgelehnt: {failure}"
                if failure
                else f"[![{name}]({prefix}/{name}/scan.png)]({prefix}/{name}/scan.png)"
            )

        lines.extend(
            [
                f"## {case}",
                "",
                "| v2 Framed | DocGeoNet | DocGeoNet, vorhergesagter Chart |",
                "|---|---|---|",
                "| " + " | ".join(cells) + " |",
                "",
            ]
        )

    lines.extend(
        [
            "## Grenzen und Quellen",
            "",
            "rotate-0001 besitzt null gemeinsame SIFT-Korrespondenzen; ein sparse",
            "Geometriefehler ist dort undefiniert. Gemessene Maskenübereinstimmung",
            "ist Selbstkonsistenz, nicht Segmentierungs-Groundtruth. Keine visuelle",
            "Abnahme durch die automatischen Audits; konsumierte Regression, kein",
            "unabhängiger Generalisierungsnachweis.",
            "",
            "[WarpDoc-Attribution](../../raw-scanner-v2.md) ·",
            "[DocGeoNet-Herkunft und restriktive Forschungs-Lizenz](../../../research/docgeonet_v4/README.md)",
            "",
        ]
    )
    gallery.parent.mkdir(parents=True, exist_ok=True)
    gallery.write_text("\n".join(lines))
    return {"copied_files": len(copied), "experiments": len(receipts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gallery", type=Path, required=True)
    args = parser.parse_args()
    print(export(args.output, args.gallery))


if __name__ == "__main__":
    main()
