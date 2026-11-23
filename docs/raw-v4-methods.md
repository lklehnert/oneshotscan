# Raw v4: Richtung einer vollständigen Scan-Pipeline

**Vorläufige Auswahl:** v4 Localized für die Geometrie. Als Beleuchtungsstufe
`classical`, wenn ein gleichmäßiger, heller Papierhintergrund Priorität hat,
oder `chroma-global`, wenn Vordergrundtreue und der Schutz vor zusätzlichem
Clipping wichtiger sind. Den Zielkonflikt kann diese Runde nicht auflösen.
Kein neuer Standard und kein Ergebnis auf einem unabhängigen Endtest.

[Protokoll](raw-v4-methods-protocol.md) ·
[Chromatische Kontrollen](raw-v4-chroma-protocol.md) ·
[Vollständiger Messbericht](data/raw-v4-methods/report.json)

## Was getestet wurde

Zwei kleine Modelle (Koordinatenresiduum und Log-Lichtfeld) wurden auf einer
CIP RTX 2080 mit je 1.200 Schritten trainiert. Je 1.000 prozedurale Dokumente
und 160 mit separatem Seed erstellte Validierungsdokumente; keine Trainingsbilder
aus UVDoc oder WarpDoc. Das Lichtmodell gibt nur Gains aus, keine RGB-Textur.
Zur Kontrolle wurden die achromatische und die kanalweise Anwendung desselben
gelernten Felds verglichen, sowie zwei neue analytische Chromavarianten. Die
Checkpoints wurden nach der prozeduralen Validierung gewählt, nicht auf den
Benchmarkfotos. Validierungsfehler: Koordinaten 0,011132 → 0,008305 UV-Einheiten;
Log-Licht 0,38729 → 0,07400.

* **24 Stufenkombinationen**, auf 60 kontrollierten Kompositionen aus 12
  WarpDoc-Dokumenten: sauber, Wölbung/diffus, Knick/Halbschatten,
  Scherung/Farbstich und gemischt mit Sensor-Clipping. In diesem Test bedeutet
  „v4“ die Identität im bereits grob entzerrten Chart, nicht ein neu ausgeführtes
  v4-Netz auf einem simulierten Kamerafoto.
* **62 Realfoto-Replays** mit eingefrorenen Koordinaten vor dem Referenzzugriff:
  50 UVDoc und 12 WarpDoc. Die drei nativen Kompositionen sind hier nicht
  enthalten (Original-RGB für diesen Lauf nicht vorhanden).
* **50 registrierte UVDoc-Leerblattaufnahmen** liefern einen zusätzlichen
  photometrischen Vergleich auf unveränderter v4-Geometrie. Gemessen wird im
  vom Datensatz verwendeten sRGB-Kompositionsraum gegen
  `clip(0.97 × Rohscan / Leerblatt, 0, 1)`. 95,9 % der Ausgabepixel pro Scan
  erfüllen im Mittel den Gültigkeitsfilter. Das ist ein Kompositionsproxy, keine
  unabhängige absolute Albedomessung.

## Geometrie: keine neue Standardstufe

| Foto-Replay, Median / p95 | v4 Localized | Direkt gelernt | Mittelung von vier Spiegelansichten, Halbschritt |
|---|---:|---:|---:|
| UVDoc, Foto-Pixel | 4,770 / 15,215 | 4,736 / 15,182 | 4,758 / 15,213 |
| WarpDoc, Anteil der Referenzdiagonale | 0,003059 / 0,012237 | 0,003101 / 0,012291 | 0,003039 / 0,012246 |

Der kleine Gewinn auf UVDoc reicht nicht: Auf WarpDoc steigt der p95 sogar
beim Halbschritt, und die synthetischen Koordinatenfehler sind praktisch
unverändert. Die Kontrollen für Rand, Orientierung der Gitterzellen und
Fotoabdeckung wurden eingehalten; sie zeigen keine geometrische Richtigkeit.
Keine Übernahme der gelernten Geometrie. Für Falten ist der nächste sinnvolle
Test eine Sammlung realer Residualfelder mit dichter Referenz, statt dieselben
simulierten Knicke nur länger zu trainieren.

## Beleuchtung: Papier und Vordergrund verlangen unterschiedliche Kompromisse

50 UVDoc-Replays, makro-gemittelter sRGB-MAE (kleiner ist besser):

| Lichtstufe nach v4 | Gesamt | Papier | Vordergrund | Farbige Flächen | Neue Sättigung |
|---|---:|---:|---:|---:|---:|
| Roh | 0,26895 | 0,30361 | 0,15465 | 0,23832 | 0 % |
| Klassisch | **0,05463** | **0,01896** | 0,10445 | 0,13702 | 0,63 % |
| Neutral geglättet | 0,11877 | 0,12691 | 0,07510 | 0,10760 | 0 % |
| Begrenztes Chroma, global | 0,10534 | 0,11203 | **0,06363** | **0,09573** | 0 % |
| Begrenztes Chroma, lokal | 0,10479 | 0,11138 | 0,06364 | 0,09697 | 0 % |
| Gelernt, neutral | 0,12044 | 0,13076 | 0,07410 | 0,11094 | 0 % |
| Gelernt, RGB | 0,12145 | 0,13203 | 0,07449 | 0,11084 | 0 % |

Das globale Chroma-Modell senkt den Vordergrundfehler gegenüber der
neutralen v4-Korrektur um rund 15 %, ohne neu gesättigte Pixel. Klassisch
bleibt klar besser im Gesamtbild, das hier von Papier dominiert wird. Auf
den synthetischen Farbstich- und Clipping-Fällen war klassisch im Gesamtbild
ebenfalls am stärksten; auf den diffusen synthetischen Fällen lag die gelernte
Variante vorne. Dieser synthetische Vorteil übertrug sich nicht auf den
UVDoc-Leerblattvergleich. Kein gelerntes Lichtmodell als Standard.

### Foto → korrigierter Scan

```sh
PYTHONPATH=src:. python -m scripts.scan_raw_v4_pipeline \
  --image foto.jpg --output scan --device cuda --light chroma-global
```

`--light classical` vergleicht die Variante mit dem kleinsten Gesamt-RGB-Fehler
im registrierten Test; `--light neutral-smoothed-gated` bleibt als vorsichtige
Kontrolle verfügbar. `scan.png`, `valid.png`, `backward-map.npz` und
`corrected.png` bleiben getrennt. Korrekturen verwenden die vorhandene
v4-Papiermaske, ohne sie als Sichtbarkeitsnachweis zu behandeln.

Beide Varianten wurden auf dem Originalfoto `fold-0001` komplett auf der
RTX 2080 ausgeführt. Rohscan, Maske und Rückwärtsgitter waren bytegleich.
Originale Ausgabegröße: [roh](examples/raw-v4-methods/live-fold-raw.png),
[klassisch](examples/raw-v4-methods/live-fold-classical.png),
[begrenztes Chroma](examples/raw-v4-methods/live-fold-chroma.png).

### Reproduktion und Bilder

Die ursprünglichen v4-Checkpoints werden wie im [v4-Leitfaden](raw-scanner-v4-research.md)
bezogen; die zwei kleinen Versuchsgewichte und Trainingsprotokolle stehen in
`docs/data/raw-v4-methods/`. Bei einem neuen Training getrennte Ausgabeordner
verwenden (`python -m scripts.train_raw_v4_fields {geometry,light} --output …`).

```sh
export PYTHONPATH=src:.
python scripts/fetch_warpdoc_check.py --directory data/warpdoc-check-v2
python -c 'from pathlib import Path; from scripts.evaluate_raw_scan import fetch; fetch(Path("data/raw-scan-benchmark"))'
python -m scripts.fetch_uvdoc_registered_blanks
python -m scripts.evaluate_raw_v4_fields --device cuda \
  --geometry docs/data/raw-v4-methods/geometry.pt \
  --light docs/data/raw-v4-methods/light.pt \
  --blank-data data/raw-v4-registered-blank --output artifacts/v4-fields-replay
```

Vergleiche: [Fold](examples/raw-v4-methods/real-fold-0001.png),
[Rotate](examples/raw-v4-methods/real-rotate-0000.png),
[UVDoc-Schatten](examples/raw-v4-methods/real-00041.png),
[synthetischer Knick](examples/raw-v4-methods/synthetic-fold-0001.png).
Weitere Bilder liegen neben diesen Dateien. Die Messdaten enthalten alle Arme,
auch unveränderte Prüfungen und die Fälle ohne gemeinsame WarpDoc-Messpunkte.
