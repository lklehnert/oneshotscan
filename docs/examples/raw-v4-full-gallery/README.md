# V4 Localized: vom Eingangsbild zum beleuchtungskorrigierten Scan

Alle **65 Fälle** des eingefrorenen V4-Bestands, davon **65 V4-Scans**:
50 UVDoc-Benchmarkbilder, 12 WarpDoc-Kamerafotos und 3 ältere native
Entwicklungskompositionen. Keine Auswahl nach der Qualität der Lichtkorrektur.

| Kapitel | Fälle |
|---|---:|
| [UVDoc 00000–00009](uvdoc-00000-00009.md) | 10 |
| [UVDoc 00010–00019](uvdoc-00010-00019.md) | 10 |
| [UVDoc 00020–00029](uvdoc-00020-00029.md) | 10 |
| [UVDoc 00030–00039](uvdoc-00030-00039.md) | 10 |
| [UVDoc 00040–00049](uvdoc-00040-00049.md) | 10 |
| [WarpDoc](warpdoc.md) | 12 |
| [Native Kompositionen](native.md) | 3 |

## Ein Blick in die Galerie · [WarpDoc `rotate-0000`](warpdoc.md#rotate-0000)

[![rotate-0000: Eingangsbild, V4-Rohscan und vier Lichtkorrekturen](images/warpdoc/rotate-0000.jpg)](images/warpdoc/rotate-0000.jpg)

## Was verglichen wird

Die Bilder sind klickbare JPEG-Vorschauen mit vollständigen Bildfeldern.
Die Zeilen werden von links nach rechts gelesen:

1. **Eingangsbild** ohne eingezeichnete Hilfen; die nativen Fälle sind bereits
   veröffentlichte Kompositionen, keine neuen unberührten Handyfotos.
2. **V4 Localized roh:** einmal aus dem EXIF-orientierten Original gerendert,
   auf dem archivierten V4-Gitter und mit 1.200 Pixeln an der langen Kante.
3. **Klassisch:** kanalweise Korrektur in Richtung eines hellen Papierweiß.
4. **Klassisch, begrenzt:** nur Aufhellung, maximal vierfacher linearer Gain,
   ohne neue 8-Bit-Sättigung. Bessere Erhaltung des Vordergrunds ist nicht garantiert.
5. **Chroma global:** sanftere Korrektur aus einem neutralen Gain-Feld und einem
   global geschätzten Farbstich.
6. **Relativ:** Aufhellung in Richtung der helleren Papierstellen derselben
   Seite; eine Schwelle unterdrückt Eingriffe bei schwacher Variation.

Alle vier Lichtkorrekturen verwenden exakt denselben Rohscan. Sie ändern weder
Gitter noch Fotogültigkeit. Außerhalb von Foto-Support UND projizierter
**vorhergesagter** Papiermaske bleiben die Pixel vor der JPEG-Vorschau exakt
unverändert. Die 5 bereits veröffentlichten V4-Rohscans und Masken
wurden gegen den Replay pixelgenau geprüft. Keine neue Geometrie-Inferenz;
kein Gewichtedownload und keine Referenz als Eingang der Lichtkorrektur.

**Keine Rangliste und kein neuer Default.** Geometriefehler bleiben sichtbar.
Jung/Kligler sind separate Lichtbenchmarks und nicht Teil des V4-Fallbestands;
ihre Bilder werden hier nicht veröffentlicht. Zur Interpretation:
[Geometriebericht](../../data/raw-scanner-v4/localization/scores/report.json) · [V4-Lokalisierung](../../raw-scanner-v4-research.md) ·
[früherer Fünfervergleich](../raw-scanner-v4/gallery.md) · [Lichtmessungen](../../raw-v4-regional.md).

## Reproduzieren und verlustfrei exportieren

Die Originale werden gegen die archivierten Quell-SHA256 geprüft. Datenquellen:
[UVDoc-Receipt](../../data/raw-scanner-v2/uvdoc-receipt.json) · [WarpDoc-Receipt](../../data/raw-scanner-v2/warpdoc-receipt.json) ·
[Bildprovenienz und Rechtehinweise](../../data/raw-scanner-evidence.md). Die native Eingabe kommt aus
`docs/examples/content-cyclic-native-v1/`. Datensatzbilder sind nicht durch die
MIT-Lizenz der Modellimplementierung lizenziert.

```sh
PYTHONPATH=src:. python -m scripts.export_raw_v4_gallery \
  --output artifacts/raw-v4-gallery-replay --lossless
```

Erwartet `data/raw-scan-benchmark` und `data/warpdoc-check-v2`; abweichende Pfade
sind über die CLI einstellbar. `--lossless` schreibt pro Fall zusätzlich
`scan.png`, vier PNG-Korrekturen, `valid.png`, `lighting-support.png` und
`backward-map.npz` nach `full/`. Ohne den Schalter entstehen nur die Webseiten,
Vorschauen und die [Prüfliste](manifest.json) mit Quellen-, Gitter- und
Pixelhashes (unkomprimierte 8-Bit-Arrays vor dem JPEG), Korrekturanteilen und
aufgezeichneten Ablehnungen. Nur die kompakten Vorschauen liegen im Repo.
