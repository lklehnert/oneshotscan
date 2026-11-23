# Raw Scanner v4: Innengeometrie und Beleuchtung getrennt geprüft

**V4 bleibt für die Geometrie unverändert.** Zwei neue Geometriearme waren bei
WarpDoc schlechter. Ein separater Versuch zur Beleuchtung hilft gegen diffuse
Schatten und ist bei Druckfarben zurückhaltender als die alte Korrektur. Er ist
keine Lösung für jede Beleuchtung und bleibt optional.

[Vorab-Protokoll](raw-v4-followup-protocol.md) ·
[Separates Protokoll für den Beleuchtungsschalter](raw-v4-light-gate-protocol.md) ·
[Vergleichsbilder](examples/raw-v4-followup/gallery.md)

Die [breitere Folgestudie](raw-v4-methods.md) ergänzt GPU-trainierte
Feldmodelle, begrenzte Farbkorrektur und einen registrierten Beleuchtungsvergleich
in UVDoc. Sie enthält auch einen direkten Foto-zu-Scan-Aufruf.

## Geometrie: V4-Rand festhalten und nur das Innere ändern

Die Hypothese war, dass die stärkere Papierlokalisierung von V4 und die
Innengeometrie der vier Balanced-Ansichten komplementär sind. Beide Arme
übernehmen 50 % des Balanced-Residuums gegenüber Localized, nachdem der
Randanteil abgezogen wurde. Ein Arm richtet dazu zuerst die vier **vorhergesagten**
Ecken projektiv aus. Der Rand bleibt exakt V4; Referenzen wurden erst nach dem
Einfrieren der Gitter geöffnet. Die 65 archivierten Localized-Messungen wurden
mit derselben Auswertung reproduziert.

| Daten und Metrik | V4 Localized | Innenresiduum | Projektiv ausgerichtetes Innenresiduum |
|---|---:|---:|---:|
| UVDoc, 50 Fälle, Median / p95 in Foto-Pixeln | 4.770 / 15.215 | 4.770 / 15.215 | 4.770 / 15.215 |
| Native, 3 Fälle, Median / p95 in Foto-Pixeln | 502.307 / 908.249 | 500.891 / 908.012 | 501.520 / 908.290 |
| WarpDoc, 565 ausgewertete Punkte, Median / p95 als Referenzdiagonal-Anteil | 0.003059 / 0.012237 | 0.003776 / 0.012863 | 0.003733 / 0.013015 |

Auf `fold-0001` steigt der p95 von 0.007779 auf 0.011102 bzw. 0.010238.
Auf `rotate-0000` senkt der projektive Arm den p95 geringfügig (0.081181 →
0.079725), verschlechtert aber den Median (0.001840 → 0.004350). Bei
`rotate-0001` fehlt der gültige Balanced-Geber; der Fallback bleibt exakt V4,
und die Korrespondenzmetrik ist wegen fehlender gemeinsamer Punkte undefiniert.
**Kein Geometrie-Upgrade.** Der Versuch beantwortet eine konkrete Frage:
Randtreue allein macht die Innengeometrie aus einer anderen Analyse nicht
zuverlässiger. WarpDoc misst hier nur dieselben spärlichen Referenzpunkte, keine
dichte Geometrie oder lesbaren Text.

[Eingefrorene Versuchsidentitäten](data/raw-v4-followup/geometry-freeze.json) und
[65 Einzelmessungen](data/raw-v4-followup/geometry.json). Die vollständigen
neuen NPZ-Gitter werden beim Reproduzieren erzeugt; die veröffentlichte JSON ist
ein Beleg, kein vollständiger Artefaktbaum.

## Beleuchtung: neutraler Gewinn statt kanalweisem Aufhellen

Die alte Morphologie-Korrektur ist eine sinnvolle Vergleichsbasis: Sie kann auch
einen Farbstich ausgleichen, kann dafür aber Druckfarben verschieben. Beide neuen
Varianten schätzen Licht aus vermutetem Papier und multiplizieren die drei
linearen RGB-Kanäle mit **demselben** Faktor (höchstens 3). Sie dürfen weder
abdunkeln noch einen neuen 8-Bit-Kanalwert 255 erzeugen. Die Glättung arbeitet
auf den Beleuchtungsproben, nicht auf dem Text. Sie kann sich trotzdem irren,
etwa wenn graue Grafiken als Papierproben gelten. Der neue Schalter ist ein
separater Versuch zur Vermeidung solcher unnötigen Eingriffe.

48 kontrollierte Kompositionen aus zwölf digitalen Dokumenten messen gegen
einen bekannten, unbeschatteten Zielwert. Angaben sind pro Dokument gemittelte
sRGB-MAE (0–1), kleiner ist besser:

| Fall und Messbereich | Ohne | Klassisch | Neutral | Neutral geglättet |
|---|---:|---:|---:|---:|
| Diffuser Schatten, gesamtes RGB | 0.15626 | 0.03563 | 0.03368 | **0.03035** |
| Diffuser Schatten, Vordergrund | 0.08455 | 0.04549 | 0.03460 | **0.02718** |
| Harter Schatten, gesamtes RGB | 0.26651 | **0.03512** | 0.03891 | 0.03783 |
| Harter Schatten, farbige Flächen | 0.16950 | 0.11382 | 0.05668 | **0.04473** |
| Farbstich, gesamtes RGB | 0.19014 | **0.03538** | 0.05099 | 0.05024 |
| Sauberes Bild, gesamtes RGB | **0** | 0.03602 | 0.00810 | 0.00732 |

Die neutralen Varianten erzeugten in diesen Kompositionen **keine** neue
Sättigung; bei der klassischen Korrektur waren es je nach Feld im Mittel
0.16–0.18 % neue gesättigte Pixel. Der gemeinsame Gewinn bewahrt die vorhandenen
Kanalverhältnisse, korrigiert also einen vorhandenen Farbstich **nicht**.

Auf den zwölf echten V4-Scans sinkt die mediane Helligkeitsspanne p90–p10
in den festgehaltenen Papierproben von 0.110 roh auf 0.047 klassisch bzw. 0.016
neutral geglättet. Die beiden Fälle `incomplete` bleiben beim geglätteten Arm
ungleichmäßiger als mit dem klassischen Arm. Das ist ein Gleichmäßigkeitsmaß
auf einer **vorhergesagten** Papierregion, kein Nachweis richtiger Farben,
besserer Lesbarkeit oder wiedergewonnener verdeckter Schrift. Die echten Fotos
haben hier keine pixelgenaue photometrische Referenz. Alle Eingriffe sind auf
die verwendete Analyseregion beschränkt.

### Weniger unnötige Eingriffe

Der separate Schalter `neutral-smoothed-gated` ließ **11 von 12** künstlich
unbeschatteten Seiten exakt unverändert; `fold-0001` änderte er weiterhin. In
den drei künstlichen Schatten-/Farbstich-Szenarien griff er bei allen je zwölf
Seiten ein; die Messwerte entsprachen dort der ungeschalteten Variante. Auf
den Originalfotos griff er bei **5 von 12** Scans ein, darunter `fold-0001`
und `random-0000`. Der Median der echten Papierhelligkeitsspanne war mit
Schalter 0.066 statt 0.016 ohne Schalter: Weniger Eingriffe kosten dort also
auch potenziell nützliche Korrekturen. Es ist eine konservative Option, keine
verlässliche Schattenklassifikation.

Der vollständige Bericht `docs/data/raw-v4-followup/lighting.json` enthält alle
Einzelergebnisse und die Vordergrund-, Farb-, Gradienten- und Sättigungsmetriken.

## Selbst ausprobieren

Das Repository-Skript arbeitet auf einem vorhandenen Ausgabeordner des
[V4-Scanners](raw-scanner-v4-research.md) und schreibt ein separates
`corrected.png` samt Gain-Karte und Diagnose. `scan.png`, `valid.png` und
das Gitter bleiben unverändert.

```sh
PYTHONPATH=src:. python -m scripts.relight_raw_v4 \
  --scan mein-v4-scan --output mein-v4-scan-licht \
  --method neutral-smoothed-gated
```

Mit `--source-paper-mask` lässt sich optional eine zum Originalfoto passende
V4-Papiermaske angeben. Ohne diese Option verwendet das Skript allein die
Fotogrenzenmaske und die beobachteten Farben; die Realfoto-Messung nutzt die
zusätzliche V4-Maske. Für den ungeschalteten Vergleich `--method neutral-smoothed`
oder `--method classical` wählen.

### Reproduktion

Von der Repository-Wurzel, mit Python 3.12 und `requirements-raw.txt` inkl.
CPU-Torch für den historischen Geometriescorer. Keine Modellgewichte oder GPU
nötig; die Arbeit verwendet archivierte V4-Gitter.

```sh
export PYTHONPATH=src:.
python scripts/fetch_warpdoc_check.py --directory data/warpdoc-check-v2
python -m scripts.evaluate_raw_v4_interior freeze --output artifacts/v4-new-geometry
python -m scripts.evaluate_raw_v4_interior score --output artifacts/v4-new-geometry
python -m scripts.evaluate_raw_v4_interior render --output artifacts/v4-new-geometry
python -m scripts.evaluate_raw_v4_lighting --output artifacts/v4-new-lighting
python -m pytest -q tests/test_raw_v4_followup.py tests/test_raw_v4_localization.py
```
