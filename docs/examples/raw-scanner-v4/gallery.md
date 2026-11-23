# Alle fünf Problemfälle: Lokalisierungsversuch

[Zur vollständigen V4-Galerie mit Beleuchtungskorrektur](../raw-v4-full-gallery/README.md)

**Kein Nachweis, dass alle fünf Fälle gelöst sind.** Links öffnen die vollständigen,
verlustfreien Ergebnis-PNGs. Die kleine Eingangsansicht ist ein JPEG-Diagnosebild
mit vorhergesagter Papiermaske und Gitter, keine unabhängig annotierte Wahrheit.
Die automatischen Audits zertifizieren Koordinaten und Original-RGB-Abtastung,
nicht visuelle Scanqualität. `valid.png` bezeichnet ausschließlich Fotogrenzen.

[Einordnung und Bedienung](../../raw-scanner-v4-research.md) ·
[Alle65Messungen](../../data/raw-scanner-v4/localization/scores/report.json)

## fold-0001

| Eingang + vorhergesagte Abgrenzung | v2 Balanced | v2 Framed | Localized, experimentell |
|---|---|---|---|
| ![Vorhergesagte Maske und Gitter](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/input-overlay.jpg) | [![balanced](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/balanced/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/balanced/scan.png) | [![framed](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/framed/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/framed/scan.png) | [![localized](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/localized/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/fold-0001/localized/scan.png) |

Unverändert zum eingefrorenen v2-Framed-Gitter; kein neuer Falten-/Krümmungsfix.

Abtastpunkte auf **vorhergesagtem** Papier: 99.91% → 99.91%. Abdeckung der vorhergesagten Maske: 97.91% → 97.91%.
Das ist Selbstkonsistenz, keine gemessene Segmentierungsgenauigkeit.

## rotate-0000

| Eingang + vorhergesagte Abgrenzung | v2 Balanced | v2 Framed | Localized, experimentell |
|---|---|---|---|
| ![Vorhergesagte Maske und Gitter](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/input-overlay.jpg) | [![balanced](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/balanced/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/balanced/scan.png) | [![framed](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/framed/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/framed/scan.png) | [![localized](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/localized/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/rotate-0000/localized/scan.png) |

Rettung angewendet.

Abtastpunkte auf **vorhergesagtem** Papier: 88.38% → 99.95%. Abdeckung der vorhergesagten Maske: 91.50% → 97.13%.
Das ist Selbstkonsistenz, keine gemessene Segmentierungsgenauigkeit.

## rotate-0001

| Eingang + vorhergesagte Abgrenzung | v2 Balanced | v2 Framed | Localized, experimentell |
|---|---|---|---|
| ![Vorhergesagte Maske und Gitter](../../data/raw-scanner-v4/localization/warpdoc/rotate-0001/input-overlay.jpg) | Abgelehnt: Predicted grid has folded, mirrored or degenerate cells | [![framed](../../data/raw-scanner-v4/localization/warpdoc/rotate-0001/framed/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/rotate-0001/framed/scan.png) | [![localized](../../data/raw-scanner-v4/localization/warpdoc/rotate-0001/localized/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/rotate-0001/localized/scan.png) |

Rettung angewendet.

Abtastpunkte auf **vorhergesagtem** Papier: 85.51% → 99.88%. Abdeckung der vorhergesagten Maske: 95.22% → 96.87%.
Das ist Selbstkonsistenz, keine gemessene Segmentierungsgenauigkeit.

## random-0000

| Eingang + vorhergesagte Abgrenzung | v2 Balanced | v2 Framed | Localized, experimentell |
|---|---|---|---|
| ![Vorhergesagte Maske und Gitter](../../data/raw-scanner-v4/localization/warpdoc/random-0000/input-overlay.jpg) | [![balanced](../../data/raw-scanner-v4/localization/warpdoc/random-0000/balanced/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/random-0000/balanced/scan.png) | [![framed](../../data/raw-scanner-v4/localization/warpdoc/random-0000/framed/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/random-0000/framed/scan.png) | [![localized](../../data/raw-scanner-v4/localization/warpdoc/random-0000/localized/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/random-0000/localized/scan.png) |

Unverändert zum eingefrorenen v2-Framed-Gitter; kein neuer Falten-/Krümmungsfix.

Abtastpunkte auf **vorhergesagtem** Papier: 99.80% → 99.80%. Abdeckung der vorhergesagten Maske: 98.58% → 98.58%.
Das ist Selbstkonsistenz, keine gemessene Segmentierungsgenauigkeit.

## random-0001

| Eingang + vorhergesagte Abgrenzung | v2 Balanced | v2 Framed | Localized, experimentell |
|---|---|---|---|
| ![Vorhergesagte Maske und Gitter](../../data/raw-scanner-v4/localization/warpdoc/random-0001/input-overlay.jpg) | [![balanced](../../data/raw-scanner-v4/localization/warpdoc/random-0001/balanced/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/random-0001/balanced/scan.png) | [![framed](../../data/raw-scanner-v4/localization/warpdoc/random-0001/framed/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/random-0001/framed/scan.png) | [![localized](../../data/raw-scanner-v4/localization/warpdoc/random-0001/localized/scan.png)](../../data/raw-scanner-v4/localization/warpdoc/random-0001/localized/scan.png) |

Unverändert zum eingefrorenen v2-Framed-Gitter; kein neuer Falten-/Krümmungsfix.

Abtastpunkte auf **vorhergesagtem** Papier: 99.49% → 99.49%. Abdeckung der vorhergesagten Maske: 97.01% → 97.01%.
Das ist Selbstkonsistenz, keine gemessene Segmentierungsgenauigkeit.

## Grenzen des Vergleichs

Bei rotate-0000 sinkt der sparse Textpunkt-Median, aber p95 und Maximum werden
leicht schlechter. Das ist kein vollständiger Geometrieerfolg. Bei rotate-0001
gibt es null gemeinsame SIFT-Korrespondenzen: Geometriefehler sind undefiniert,
nicht null. Alle Fälle sind bereits verwendete Entwicklungs-/Regressionsfälle.

Quellen/Attribution der WarpDoc-Aufnahmen: siehe den unveränderten
[v2Datensatznachweis](../../raw-scanner-v2.md). Keine neuen Referenzbilder
werden zur Inferenz oder Auswahl verwendet.
