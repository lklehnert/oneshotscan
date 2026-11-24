"""Replay all archived V4 maps into a browsable illumination comparison."""

import argparse
import hashlib
from os.path import relpath
from pathlib import Path
import shutil

import cv2
import numpy as np
from PIL import Image, ImageDraw

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.pipeline.raw_scan import render_raw
from research.raw_v4_followup.light import projected_paper
from research.raw_v4_methods.regional import regional_variants
from research.raw_v4_methods.relative import relative_variants
from scripts.evaluate_raw_v4_interior import ARCHIVE, archive_rows, digest, read_map

NATIVE_DATA = Path("docs/examples/content-cyclic-native-v1")
PANELS = (
    ("photo", "1  Eingangsbild"),
    ("raw", "2  V4 Localized: roh"),
    ("classical", "3  Klassisch"),
    ("bounded-classical", "4  Klassisch, begrenzt"),
    ("chroma-global", "5  Chroma global"),
    ("relative-rgb-gated", "6  Relativ: Papierton erhalten"),
)
LEARNED_PANELS = (
    *PANELS[:2],
    ("bounded-classical", "3  Klassisch, begrenzt"),
    ("paired", "4  V2: aus dem Originalfoto"),
    ("equivariance-gated", "5  V7: mit Papierankern"),
    ("transmission", "6  V7: Lichtfeld (Transmission)"),
)


def source_path(row, uvdoc_data, warpdoc_data):
    dataset, case = row["dataset"], row["id"]
    if dataset == "uvdoc":
        return uvdoc_data / "img" / f"{case}.png"

    if dataset == "native":
        return NATIVE_DATA / f"{case}-input.png"

    category, number = case.rsplit("-", 1)
    return warpdoc_data / "image" / category / f"{number}.jpg"


def encoded(image):
    return np.rint(image * 255).astype(np.uint8)


def pixel_digest(pixels):
    return hashlib.sha256(pixels.tobytes()).hexdigest()


def montage(path, images, panels=PANELS):
    """Two rows of three, keeping full frames and their original aspect ratios."""
    width, padding, header = 380, 10, 32
    prepared = []
    for name, label in panels:
        thumb = Image.fromarray(images[name])
        thumb.thumbnail((width, 516), Image.Resampling.LANCZOS)
        prepared.append((label, thumb))

    row_heights = [max(im.height for _, im in prepared[i : i + 3]) for i in (0, 3)]
    canvas = Image.new(
        "RGB",
        (width * 3 + padding * 4, sum(row_heights) + header * 2 + padding * 3),
        "#e9edf1",
    )
    draw = ImageDraw.Draw(canvas)
    y = padding
    for row, height in enumerate(row_heights):
        for col, (label, thumb) in enumerate(prepared[row * 3 : (row + 1) * 3]):
            x = padding + col * (width + padding)
            draw.rectangle((x, y, x + width - 1, y + header - 1), fill="#1d2733")
            draw.text((x + 10, y + 8), label, fill="white", font_size=16)
            canvas.paste(thumb, (x + (width - thumb.width) // 2, y + header))

        y += header + height + padding

    canvas.save(path, quality=92, subsampling=0, optimize=True)


def archived_pixels(map_path, raw, valid):
    scan_path, valid_path = map_path.with_name("scan.png"), map_path.with_name(
        "valid.png"
    )
    if not scan_path.exists() and not valid_path.exists():
        return False

    with Image.open(scan_path) as scan, Image.open(valid_path) as mask:
        np.testing.assert_array_equal(raw, np.asarray(scan), err_msg=str(scan_path))
        np.testing.assert_array_equal(valid, np.asarray(mask), err_msg=str(valid_path))

    return True


def learned_fields(models, photo, mask, xy, raw, support):
    from research.raw_v4_methods.anchor_fusion import fuse_anchored
    from research.raw_v4_methods.intrinsic import (
        calibrate_relative,
        infer_field,
        project_field,
        render_field,
        uses_context,
    )

    results = {}
    for name, (net, edge, mode) in models.items():
        coarse = infer_field(net, photo, mask, edge, context=uses_context(mode))
        projected = project_field(coarse, xy, photo.shape[:2], support.shape)
        prior = calibrate_relative(projected)
        if name == "equivariance-gated":
            prior = fuse_anchored(raw, support, prior)["anchored-gated"]

        results[name] = render_field(raw, support, prior)

    return results


def export_case(row, photo_path, output, *, lossless=False, models=None):
    dataset, case = row["dataset"], row["id"]
    if digest(photo_path) != row["file_sha256"]:
        raise ValueError(f"Photo hash does not match the V4 record: {photo_path}")

    photo = read_rgb(photo_path)
    if tuple(row["source_hw"]) != photo.shape[:2]:
        raise ValueError(f"Photo shape does not match the V4 record: {photo_path}")

    localized = row["methods"]["localized"]
    failures = {
        name: arm["failure"] for name, arm in row["methods"].items() if arm["failure"]
    }
    record = {
        "dataset": dataset,
        "id": case,
        "source_file_sha256": row["file_sha256"],
        "failures": failures,
        "preview": None,
    }
    if localized["failure"]:
        return record

    xy, shape = read_map(row, "localized")
    map_path = ARCHIVE / localized["map_file"]
    source_mask = ARCHIVE / dataset / case / "paper-mask.png"
    mask = cv2.imread(str(source_mask), cv2.IMREAD_GRAYSCALE)
    if mask is None or mask.shape != photo.shape[:2]:
        raise ValueError(f"Invalid archived paper mask: {source_mask}")

    raw, valid = render_raw(photo, xy, shape)
    paper = projected_paper(mask, xy, shape)
    support = valid & paper
    raw_rgb = encoded(raw)
    valid_png = valid.astype(np.uint8) * 255
    verified = archived_pixels(map_path, raw_rgb, valid_png)

    regional, _ = regional_variants(raw, valid, paper)
    fields = None
    if models is not None:
        panels = LEARNED_PANELS
        fields = learned_fields(models, photo, mask >= 128, xy, raw, support)
        variants = regional | {name: field.corrected for name, field in fields.items()}
    else:
        panels = PANELS
        relative = relative_variants(raw, valid, paper, methods=("relative-rgb-gated",))
        variants = regional | relative

    images = {"photo": encoded(photo), "raw": raw_rgb}
    changed = {}
    for name, _ in panels[2:]:
        if name == "transmission":
            transmission = np.exp(-fields["equivariance-gated"].requested_log_gain)
            transmission[~support] = (1, 0, 1)
            images[name] = encoded(transmission)
            continue

        corrected = variants[name]
        np.testing.assert_array_equal(corrected[~support], raw[~support])
        images[name] = encoded(corrected)
        changed[name] = float(np.any(images[name] != raw_rgb, axis=-1).mean())

    preview = Path("images") / dataset / f"{case}.jpg"
    (output / preview).parent.mkdir(parents=True, exist_ok=True)
    montage(output / preview, images, panels)
    if lossless:
        full = output / "full" / dataset / case
        full.mkdir(parents=True)
        shutil.copyfile(map_path, full / "backward-map.npz")
        Image.fromarray(valid_png).save(full / "valid.png")
        Image.fromarray(support.astype(np.uint8) * 255).save(
            full / "lighting-support.png"
        )
        for name, pixels in images.items():
            if name != "photo":
                Image.fromarray(pixels).save(
                    full / ("scan.png" if name == "raw" else f"{name}.png")
                )

        if fields is not None:
            for name, field in fields.items():
                np.savez_compressed(
                    full / f"{name}-illumination.npz",
                    support=support,
                    requested_transmission=np.exp(-field.requested_log_gain),
                    applied_transmission=1 / field.applied_gain,
                )

    record.update(
        preview=preview.as_posix(),
        preview_sha256=digest(output / preview),
        canvas_hw=[int(value) for value in shape],
        map_sha256=digest(map_path),
        predicted_mask_sha256=digest(source_mask),
        raw_rgb8_sha256=pixel_digest(raw_rgb),
        valid_uint8_sha256=pixel_digest(valid_png),
        lighting_rgb8_sha256={name: pixel_digest(images[name]) for name in changed},
        archived_pixels_verified=verified,
        localized_rescue=localized["diagnostics"]["localization_rescue_used"],
        photo_support_fraction=float(valid.mean()),
        lighting_support_fraction=float(support.mean()),
        changed_rgb8_fraction=changed,
    )
    if fields is not None:
        record["transmission_preview_rgb8_sha256"] = pixel_digest(
            images["transmission"]
        )

    return record


def chapter_specs(records):
    uvdoc = [r for r in records if r["dataset"] == "uvdoc"]
    warpdoc = [r for r in records if r["dataset"] == "warpdoc"]
    native = [r for r in records if r["dataset"] == "native"]
    chapters = []
    for start in range(0, len(uvdoc), 10):
        group = uvdoc[start : start + 10]
        first, last = group[0]["id"], group[-1]["id"]
        chapters.append((f"uvdoc-{first}-{last}.md", f"UVDoc {first}–{last}", group))

    chapters.extend(
        [
            ("warpdoc.md", "WarpDoc", warpdoc),
            ("native.md", "Native Kompositionen", native),
        ]
    )
    return chapters


def preview_line(row):
    photo = row["preview"]
    if photo is None:
        return "**Kein V4-Ergebnis:** " + row["failures"]["localized"]

    extras = (
        "drei Lichtkorrekturen und V7-Lichtfeld"
        if "transmission_preview_rgb8_sha256" in row
        else "vier Lichtkorrekturen"
    )
    alt = f"{row['id']}: Eingangsbild, V4-Rohscan, {extras}"
    return f"[![{alt}]({photo})]({photo})"


def write_chapter(output, chapter):
    filename, title, rows = chapter
    index = " · ".join(f"[{r['id']}](#{r['id']})" for r in rows)
    lines = [
        f"# {title} · {len(rows)} Fälle",
        "",
        "[Zur Übersicht](README.md)",
        "",
        index,
        "",
    ]
    for row in rows:
        lines.extend([f"## {row['id']}", "", preview_line(row), ""])
        if row.get("localized_rescue"):
            lines.extend(
                ["V4-Lokalisierungsrettung aktiv; kein Nachweis eines Faltenfixes.", ""]
            )

        for arm, reason in row["failures"].items():
            if arm != "localized":
                lines.extend(
                    [f"Historischer Vergleich `{arm}` abgelehnt: {reason}.", ""]
                )

    (output / filename).write_text("\n".join(lines), encoding="utf-8")


def write_index(output, records, chapters, *, weights=None):
    def link(path):
        return Path(relpath(path, output)).as_posix()

    success = sum(row["preview"] is not None for row in records)
    verified = sum(row.get("archived_pixels_verified", False) for row in records)
    totals = " |\n".join(
        f"| [{title}]({filename}) | {len(rows)}" for filename, title, rows in chapters
    )
    source_uvdoc = link("docs/data/raw-scanner-v2/uvdoc-receipt.json")
    source_warpdoc = link("docs/data/raw-scanner-v2/warpdoc-receipt.json")
    geometry = link("docs/data/raw-scanner-v4/localization/scores/report.json")
    lighting = link("docs/raw-v4-regional.md")
    evidence = link("docs/data/raw-scanner-evidence.md")
    research = link("docs/raw-scanner-v4-research.md")
    legacy_gallery = link("docs/examples/raw-scanner-v4/gallery.md")
    photo = next(
        row
        for row in records
        if (row["dataset"], row["id"]) == ("warpdoc", "rotate-0000")
    )
    if weights is None:
        comparisons = """3. **Klassisch:** kanalweise Korrektur in Richtung eines hellen Papierweiß.
4. **Klassisch, begrenzt:** nur Aufhellung, maximal vierfacher linearer Gain,
   ohne neue 8-Bit-Sättigung. Bessere Erhaltung des Vordergrunds ist nicht garantiert.
5. **Chroma global:** sanftere Korrektur aus einem neutralen Gain-Feld und einem
   global geschätzten Farbstich.
6. **Relativ:** Aufhellung in Richtung der helleren Papierstellen derselben
   Seite; eine Schwelle unterdrückt Eingriffe bei schwacher Variation."""
        count = "vier"
        checkpoint_args = ""
        optional_files = ""
    else:
        classical = link("docs/examples/raw-v4-full-gallery/README.md")
        evaluation = link("docs/raw-v4-light-detail.md")
        comparisons = f"""3. **Klassisch, begrenzt:** bis zu vierfache lineare Aufhellung für ungefähr weißes Papier.
4. **V2:** Feld aus dem unbeschnittenen Originalfoto mit Papiermaske.
5. **V7 + Papieranker:** Feld aus dem Originalfoto, lokal nachgeführt,
   sofern das Modell und die hellen Papierstellen die Korrektur stützen.
6. **V7-Lichtfeld:** angefragte lineare relative Transmission pro RGB-Kanal.
   Dunkel bedeutet stärkere geschätzte Abschattung; Magenta heißt „kein Support“.
   Einheitlicher Maßstab über alle Bilder. Kein gemessener Lichtwert.

Zum Vergleich: [klassische Vollgalerie]({classical}) · [Messungen und Gegenbeispiele]({evaluation})."""
        count = "drei"
        checkpoint_args = (
            f" \\\n  --paired-weights {weights['paired']['path']} \\\n"
            f"  --equivariance-weights {weights['equivariance-gated']['path']}"
        )
        optional_files = (
            " Bei den zwei gelernten Armen werden angefragte und angewandte\n"
            "Transmission in separaten NPZ-Dateien exportiert."
        )

    (output / "README.md").write_text(
        f"""# V4 Localized: vom Eingangsbild zum beleuchtungskorrigierten Scan

Alle **{len(records)} Fälle** des eingefrorenen V4-Bestands, davon **{success} V4-Scans**:
50 UVDoc-Benchmarkbilder, 12 WarpDoc-Kamerafotos und 3 ältere native
Entwicklungskompositionen. Keine Auswahl nach der Qualität der Lichtkorrektur.

| Kapitel | Fälle |
|---|---:|
{totals} |

## Ein Blick in die Galerie · [WarpDoc `rotate-0000`](warpdoc.md#rotate-0000)

{preview_line(photo)}

## Was verglichen wird

Die Bilder sind klickbare JPEG-Vorschauen mit vollständigen Bildfeldern.
Die Zeilen werden von links nach rechts gelesen:

1. **Eingangsbild** ohne eingezeichnete Hilfen; die nativen Fälle sind bereits
   veröffentlichte Kompositionen, keine neuen unberührten Handyfotos.
2. **V4 Localized roh:** einmal aus dem EXIF-orientierten Original gerendert,
   auf dem archivierten V4-Gitter und mit 1.200 Pixeln an der langen Kante.
{comparisons}

Alle {count} Lichtkorrekturen verwenden exakt denselben Rohscan. Sie ändern weder
Gitter noch Fotogültigkeit. Außerhalb von Foto-Support UND projizierter
**vorhergesagter** Papiermaske bleiben die Pixel vor der JPEG-Vorschau exakt
unverändert. Die {verified} bereits veröffentlichten V4-Rohscans und Masken
wurden gegen den Replay pixelgenau geprüft. Keine neue Geometrie-Inferenz;
kein Gewichtedownload und keine Referenz als Eingang der Lichtkorrektur.

**Keine Rangliste und kein neuer Default.** Geometriefehler bleiben sichtbar.
Jung/Kligler sind separate Lichtbenchmarks und nicht Teil des V4-Fallbestands;
ihre Bilder werden hier nicht veröffentlicht. Zur Interpretation:
[Geometriebericht]({geometry}) · [V4-Lokalisierung]({research}) ·
[früherer Fünfervergleich]({legacy_gallery}) · [Lichtmessungen]({lighting}).

## Reproduzieren und verlustfrei exportieren

Die Originale werden gegen die archivierten Quell-SHA256 geprüft. Datenquellen:
[UVDoc-Receipt]({source_uvdoc}) · [WarpDoc-Receipt]({source_warpdoc}) ·
[Bildprovenienz und Rechtehinweise]({evidence}). Die native Eingabe kommt aus
`docs/examples/content-cyclic-native-v1/`. Datensatzbilder sind nicht durch die
MIT-Lizenz der Modellimplementierung lizenziert.

```sh
PYTHONPATH=src:. python -m scripts.export_raw_v4_gallery \\
  --output artifacts/raw-v4-gallery-replay --lossless{checkpoint_args}
```

Erwartet `data/raw-scan-benchmark` und `data/warpdoc-check-v2`; abweichende Pfade
sind über die CLI einstellbar. `--lossless` schreibt pro Fall zusätzlich
`scan.png`, {count} PNG-Korrekturen, `valid.png`, `lighting-support.png` und
`backward-map.npz` nach `full/`.{optional_files} Ohne den Schalter entstehen nur die Webseiten,
Vorschauen und die [Prüfliste](manifest.json) mit Quellen-, Gitter- und
Pixelhashes (unkomprimierte 8-Bit-Arrays vor dem JPEG), Korrekturanteilen und
aufgezeichneten Ablehnungen. Nur die kompakten Vorschauen liegen im Repo.
""",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--uvdoc-data", type=Path, default=Path("data/raw-scan-benchmark")
    )
    parser.add_argument(
        "--warpdoc-data", type=Path, default=Path("data/warpdoc-check-v2")
    )
    parser.add_argument(
        "--lossless",
        action="store_true",
        help="also save full-resolution PNGs and maps",
    )
    parser.add_argument(
        "--paired-weights", type=Path, help="V2 source-photo checkpoint"
    )
    parser.add_argument("--equivariance-weights", type=Path, help="V7 checkpoint")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    if (args.paired_weights is None) != (args.equivariance_weights is None):
        parser.error("Specify both checkpoints to add source-photo lighting")

    cv2.setNumThreads(2)
    models, weights = None, None
    if args.paired_weights is not None:
        import torch
        from research.raw_v4_methods.intrinsic import load_intrinsic

        torch.set_num_threads(2)
        paths = {
            "paired": args.paired_weights,
            "equivariance-gated": args.equivariance_weights,
        }
        models = {
            name: load_intrinsic(path, args.device) for name, path in paths.items()
        }
        weights = {
            name: {"path": str(path), "sha256": digest(path)}
            for name, path in paths.items()
        }

    args.output.mkdir(parents=True, exist_ok=False)
    rows = archive_rows()
    records = []
    for row in rows:
        photo_path = source_path(row, args.uvdoc_data, args.warpdoc_data)
        records.append(
            export_case(
                row, photo_path, args.output, lossless=args.lossless, models=models
            )
        )
        print(f"{row['dataset']}/{row['id']}", flush=True)

    chapters = chapter_specs(records)
    for chapter in chapters:
        write_chapter(args.output, chapter)

    write_index(args.output, records, chapters, weights=weights)
    manifest = {"schema": "raw-v4-full-lighting-gallery-v1", "cases": records}
    if weights is not None:
        manifest.update(schema="raw-v4-source-lighting-gallery-v1", weights=weights)

    write_json(args.output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
