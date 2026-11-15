"""Publish an explicitly partial archive plus all-five visual comparisons."""

import argparse
import json
from pathlib import Path

from PIL import Image

from oneshotscan.data.io import write_json
from research.raw_v3_learning.predictor import sha256
from scripts.compare_raw_v3_learning import verify_freeze


CASES = ("fold-0001", "rotate-0000", "rotate-0001", "random-0000", "random-0001")
METHODS = ("balanced", "framed", "localized")


def export(source, destination, gallery):
    receipt = verify_freeze(source)
    reports = (
        "parent-regression-audit.json",
        "parent-policy-audit.json",
        "parent-live-cuda-audit.json",
    )
    for filename in reports:
        audit = json.loads((source / filename).read_text())
        if not audit["complete"] or audit["freeze_sha256"] != sha256(
            source / "freeze.json"
        ):
            raise ValueError(f"Missing or mismatched completed audit: {filename}")

    if gallery.exists():
        raise FileExistsError(gallery)

    destination.mkdir(parents=True, exist_ok=False)
    copied = {}

    def copy(relative):
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((source / relative).read_bytes())
        copied[str(relative)] = sha256(path)

    for filename in ("freeze.json", "protocol.md", "scores/report.json", *reports):
        copy(Path(filename))

    rows = {}
    for row in receipt["per_sample"]:
        relative = Path(row["dataset"]) / row["id"]
        copy(relative / "prediction-record.json")
        copy(relative / "paper-mask.png")
        copy(Path("scores") / f"{row['dataset']}-{row['id']}.npz")
        for method in row["methods"].values():
            if method["map_file"] is not None:
                copy(Path(method["map_file"]))

        if row["dataset"] != "warpdoc" or row["id"] not in CASES:
            continue

        rows[row["id"]] = row
        for name in METHODS:
            if row["methods"][name]["failure"] is None:
                for filename in ("scan.png", "valid.png", "diagnostics.json"):
                    copy(relative / name / filename)

        with Image.open(source / relative / "localized-overlay.png") as image:
            image.thumbnail((640, 800))
            image.convert("RGB").save(
                destination / relative / "input-overlay.jpg", quality=88
            )

    if set(rows) != set(CASES):
        raise ValueError("Every user-requested case must be retained")

    files = {
        str(path.relative_to(destination)): sha256(path)
        for path in sorted(destination.rglob("*"))
        if path.is_file()
    }
    write_json(
        destination / "export-manifest.json",
        {
            "complete_export": True,
            "complete_original_freeze_archive": False,
            "scope": "All65control/localized maps, masks and scores; lossless scans/support for all5user cases; diagnostic JPEG thumbnails only",
            "original_freeze_sha256": sha256(source / "freeze.json"),
            "copied_original_bytes_sha256": copied,
            "files_sha256": files,
            "visual_inspection_certified": False,
            "note": "freeze.json is the original receipt, not a claim that every original artifact or source photograph is exported here",
        },
    )

    lines = [
        "# Alle fünf Problemfälle: Lokalisierungsversuch",
        "",
        "**Kein Nachweis, dass alle fünf Fälle gelöst sind.** Links öffnen die vollständigen,",
        "verlustfreien Ergebnis-PNGs. Die kleine Eingangsansicht ist ein JPEG-Diagnosebild",
        "mit vorhergesagter Papiermaske und Gitter, keine unabhängig annotierte Wahrheit.",
        "Die automatischen Audits zertifizieren Koordinaten und Original-RGB-Abtastung,",
        "nicht visuelle Scanqualität. `valid.png` bezeichnet ausschließlich Fotogrenzen.",
        "",
        "[Einordnung und Bedienung](../../raw-scanner-v4-research.md) ·",
        "[Alle65Messungen](../../data/raw-scanner-v4/localization/scores/report.json)",
        "",
    ]
    for case in CASES:
        row = rows[case]
        prefix = f"../../data/raw-scanner-v4/localization/warpdoc/{case}"
        cells = [f"![Vorhergesagte Maske und Gitter]({prefix}/input-overlay.jpg)"]
        for name in METHODS:
            failure = row["methods"][name]["failure"]
            cells.append(
                f"Abgelehnt: {failure}"
                if failure
                else f"[![{name}]({prefix}/{name}/scan.png)]({prefix}/{name}/scan.png)"
            )

        diagnostics = row["methods"]["localized"]["diagnostics"]
        used = diagnostics["localization_rescue_used"]
        lines.extend(
            [
                f"## {case}",
                "",
                "| Eingang + vorhergesagte Abgrenzung | v2 Balanced | v2 Framed | Localized, experimentell |",
                "|---|---|---|---|",
                "| " + " | ".join(cells) + " |",
                "",
                (
                    "Rettung angewendet."
                    if used
                    else "Unverändert zum eingefrorenen v2-Framed-Gitter; kein neuer Falten-/Krümmungsfix."
                ),
                "",
            ]
        )
        before = diagnostics["anchor_mask_agreement"]
        after = diagnostics.get("candidate_mask_agreement", before)
        lines.extend(
            [
                f"Abtastpunkte auf **vorhergesagtem** Papier: {100 * before['sampled_paper_fraction']:.2f}% → {100 * after['sampled_paper_fraction']:.2f}%. "
                f"Abdeckung der vorhergesagten Maske: {100 * before['predicted_paper_coverage']:.2f}% → {100 * after['predicted_paper_coverage']:.2f}%.",
                "Das ist Selbstkonsistenz, keine gemessene Segmentierungsgenauigkeit.",
                "",
            ]
        )

    lines.extend(
        [
            "## Grenzen des Vergleichs",
            "",
            "Bei rotate-0000 sinkt der sparse Textpunkt-Median, aber p95 und Maximum werden",
            "leicht schlechter. Das ist kein vollständiger Geometrieerfolg. Bei rotate-0001",
            "gibt es null gemeinsame SIFT-Korrespondenzen: Geometriefehler sind undefiniert,",
            "nicht null. Alle Fälle sind bereits verwendete Entwicklungs-/Regressionsfälle.",
            "",
            "Quellen/Attribution der WarpDoc-Aufnahmen: siehe den unveränderten",
            "[v2Datensatznachweis](../../raw-scanner-v2.md). Keine neuen Referenzbilder",
            "werden zur Inferenz oder Auswahl verwendet.",
            "",
        ]
    )
    gallery.parent.mkdir(parents=True, exist_ok=True)
    gallery.write_text("\n".join(lines))
    print(f"Exported {len(files)} files; copied originals are byte-identical")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("artifacts/raw-v4-localization/regression-v2"),
    )
    parser.add_argument(
        "--destination",
        type=Path,
        default=Path("docs/data/raw-scanner-v4/localization"),
    )
    parser.add_argument(
        "--gallery", type=Path, default=Path("docs/examples/raw-scanner-v4/gallery.md")
    )
    args = parser.parse_args()
    export(args.source, args.destination, args.gallery)


if __name__ == "__main__":
    main()
