# Rohtextur v4: Papierlokalisierung ist nicht gleich Entzerrung

**Zwischenstand: ein gezielter, experimentell benutzbarer Lokalisierungsmodus,
kein gelöster Falten-Scanner und kein neuer Standardmodus.** Die fünf ausdrücklich
genannten Fälle bleiben gemeinsam im Vergleich. Die bisherigen v2-/v3-Quellen,
Messungen und Modelle werden nicht nachträglich verändert.

[Weiterführende v4-Experimente](raw-v4-followup.md): Innengeometrie bei festem
v4-Rand und eine separate, vorsichtige Beleuchtungskorrektur mit neuen
Messungen und Bildvergleichen. Die rohe v4-Ausgabe bleibt unverändert.
[Vollständige V4-Galerie mit Beleuchtungskorrektur](examples/raw-v4-full-gallery/README.md):
alle 65 Eingaben, Rohscans und vier Lichtvarianten auf demselben V4-Gitter.

## Die wichtige Korrektur zu rotate-0000

Eine Verbesserung an wenigen Textkorrespondenzen kann einen Scan mit Hintergrund
und Hand nicht rechtfertigen. Deshalb werden jetzt drei verschiedene Fragen
getrennt geprüft:

1. Welche Fläche hält das Segmentierungsmodell überhaupt für Papier?
2. Welche Fläche tastet das Entzerrungsgitter tatsächlich ab? Werden große Teile
   des vorhergesagten Papiers abgeschnitten oder Nicht-Papier eingeschlossen?
3. Ist die Geometrie innerhalb dieser Fläche plausibel und genauer entzerrt?

`valid.png` beantwortet **keine** dieser Qualitätsfragen: Die Datei zeigt nur,
ob Abtastkoordinaten innerhalb des ursprünglichen Fotos liegen. Auch ein Gitter
mit ausschließlich positiven Zell-Jacobians kann das falsche Objekt abbilden.
Eine vorhergesagte Papiermaske ist ihrerseits keine unabhängig annotierte
Segmentierungswahrheit und kein Sichtbarkeits-/Verdeckungsnachweis.

## Benutzbarer Versuch: konservative Lokalisierungsrettung

Der neue Modus startet mit unverändertem v2 Framed. Nur bei einem großen
Widerspruch zur vorhergesagten Papierfläche wird eine zweite Analyse erwogen:
Papierlage aus der Maske schätzen, die **Analyse** entlang der langen Blattachse
ausrichten, den unveränderten UVDoc-Prädiktor auswerten und die resultierenden
Koordinaten wieder ins Originalfoto zurückführen.

Die Entscheidung verwendet ausschließlich Eingangsbild und Vorhersagen:

- Framed-Abtastpunkte auf vorhergesagtem Papier oder Maskenabdeckung unter90%;
- geeignete, mindestens10° von den Fotoachsen abweichende Papierlage;
- Kandidat mit mindestens98% Abtastpunkten auf vorhergesagtem Papier und95%
  Abdeckung dieser Maske;
- mindestens5 Prozentpunkte Verbesserung der Masken-/Gitterflächen-IoU;
- höchstens1 Prozentpunkt Verlust an vorhergesagter Papierabdeckung.

Andernfalls wird das **exakte Framed-Gitter** zurückgegeben. Es gibt keine
Dateinamensregel, Benchmarkkategorie, Referenzbild-, SIFT- oder OCR-Entscheidung
in dieser Inferenz. Die Schwellen wurden vor dem vollständigen Vergleich
festgeschrieben; sie sind trotzdem auf bereits verwendeten Entwicklungsfällen
entstanden, nicht auf einem neuen unabhängigen Testbestand.

### Verwendung aus dem Repository

Mit den bereits dokumentierten, SHA-geprüften UVDoc- und MBD-Checkpoints:

```sh
PYTHONPATH=src:. python -m scripts.scan_raw_localized foto.jpg \
  --output neuer-scan-ordner --device cuda --long-edge 2400
```

`--device cpu` ist eine ausdrücklich wählbare Ausführungsart, kein automatischer
Ersatz für eine fehlende GPU. `cuda` schlägt ohne CUDA fehl. Es gibt keine
Downloads bei der Inferenz. Bestehende Ausgabeverzeichnisse werden nicht
überschrieben. `--rotate 90` bedeutet eine ausdrücklich angeforderte Leselage;
der Modus garantiert keine automatische Textorientierung. `--aspect-ratio`
akzeptiert ein bekanntes Breite/Höhe-Verhältnis, schätzt aber kein physisches
A4-Format aus einem beliebig gekrümmten Foto.

Ausgabe: `scan.png`, `backward-map.npz`, `valid.png`, `diagnostics.json`.
In den Diagnosen steht `localization_rescue_used`, ob die Rettung tatsächlich
aktiv war, einschließlich der Maskenübereinstimmung und Fallback-Gründe.
Die Standard-CLI und die historischen Modi bleiben unverändert. Der Versuch
liegt bewusst außerhalb des installierten Produktionspakets.

### Was die vollständigen65 Fälle bisher belegen

- Genau zwei Rettungen: **rotate-0000 und rotate-0001**. Die übrigen63 Gitter
  bleiben bitidentisch zu Framed, insbesondere fold-0001 und beide random-Fälle.
- Auf50 UVDoc-Fällen: Framed und Localized identisch, Median4.770169px,
  p9515.214752px. Balanced bleibt mit4.687623/13.153307px in diesem Aggregat
  besser. Auch alle drei nativen Kompositionen bleiben unverändert.
- rotate-0000: Framed-Abtastpunkte auf vorhergesagtem Papier ungefähr88.38%
  →99.95%; Maskenabdeckung ungefähr91.50%→97.13%. Das ist eine erhebliche
  Verbesserung der **vorhergesagten Flächenübereinstimmung**, keine gemessene
  Segmentierungsgenauigkeit.
- rotate-0001: entsprechende Papier-Abtastfraktion ungefähr85.51%→99.88%,
  Maskenabdeckung ungefähr95.22%→96.87%. Die geometrische Genauigkeit bleibt
  mangels gemeinsamer SIFT-Korrespondenzen undefiniert, nicht perfekt.
- rotate-0000: sparse, diagonalnormalisierter Textpunkt-Median
  0.00529670→0.00183969; **p95 wird0.08089711→0.08118054 und das Maximum
  0.33870820→0.34158945 leicht schlechter**. Dieser Versuch ist deshalb
  ausdrücklich kein vollständiger Entzerrungserfolg.

[Alle fünf Bildvergleiche](examples/raw-scanner-v4/gallery.md) enthalten beide
v2-Kontrollen, den neuen Versuch, vorhergesagte Masken/Gitter und sichtbare
Ablehnungen. Die PNGs sind verlustfrei; nur die gekennzeichnete Eingangsdiagnose
ist ein verkleinertes JPEG. Automatische Replays sind keine visuelle Abnahme.

## Weitere tatsächlich implementierte Kontrollen

### Pauschale Lage-Normalisierung und zweiter Netz-Durchlauf

[Protokoll](raw-v4-geometry-protocol.md). Alle65 Fälle wurden vor dem Scoring
eingefroren. Unbedingte Lage-Normalisierung verschlechtert UVDoc erheblich:
Median/p9514.948185/74.325787px. Eine reine Rotationsschwelle schützt nicht
zuverlässig vor unnötigen Eingriffen. Ein randtreuer, gedämpfter zweiter
Netzdurchlauf erzielt4.786845/15.189280px, aber keine verlässliche Verbesserung
der fünf Problemfälle. Beides wird nicht als allgemeines Upgrade übernommen.

### Vier vollständige gekrümmte Papierkanten

[Protokoll](raw-v4-boundary-protocol.md). Kontur in vier geordnete Randkurven
zerlegen, kubisch glätten, Coons-Fläche bilden; zusätzlich eine Variante mit
gelerntem Innenresiduum und eine konservativ gegatete Variante. Das isoliert
das Problem geometrisch, beweist aber keine richtige Materialparametrisierung:
Bildbogenlänge ist nicht Papierbogenlänge.

UVDoc Median/p95: reine Randfläche14.004736/55.443001px, Rand plus Modellresiduum
12.870070/53.055729px. Die gegatete Variante bleibt auf UVDoc exakt Framed;
breiter Randersatz verschlechtert unter anderem fold-0001/random-0000. Keine
pauschale Übernahme und kein behaupteter Faltenfix.

### Anderer veröffentlichter Geometrieprior: original DocTr/GeoTr

[Dichter Arm](raw-v4-geotr-protocol.md) und separat festgelegter
[45×31-Kontrollarm](raw-v4-geotr-coarse-protocol.md). Die dichte Darstellung
verletzt unter den unveränderten Sicherheitsregeln in50/65 Fällen die
Zellorientierung, darunter alle fünf genannten Fälle. Ein festes grobes Gitter
reduziert das auf fünf WarpDoc-Ablehnungen, aber fold-0001 und rotate-0000
bleiben abgelehnt. UVDoc7.992/21.740px ist schlechter als beide v2-Kontrollen.
Ein positives Gitter auf rotate-0001 isoliert das Papier ebenfalls nicht
zuverlässig. Ablehnungen und Null-Korrespondenzen bleiben im Bericht erhalten.

Das ist **original DocTr**, nicht das frühere mangels veröffentlichter Gewichte
nicht ausführbare DocTr++. Code/Gewichte haben restriktive nichtkommerzielle,
Attributions- und Share-Alike-Bedingungen. Sie bleiben isolierte Forschung,
nicht Bestandteil der MIT-Produktionspipeline oder des Wheels.

### Weiterer unabhängiger Modelltyp: DocGeoNet

[Festgelegtes Protokoll](raw-v4-docgeonet-protocol.md), offizieller Commit
`ead1d371b3c6eefdc054b4d6e633e561c83ef80e`. Weltkoordinaten- und
Textstrukturmerkmale liefern gemeinsam die Geometrie; der zusätzliche
Dreikanal-Ausgang ist keine restaurierte RGB-Textur und wird nicht gerendert.
Das offizielle Geometriemodell wird strikt geladen und tatsächlich auf der
RTX2080 ausgeführt. Alle65 Vorhersagen sind vor dem Scoring eingefroren.

Ein festes45×31-Koordinatengitter besteht die Sicherheitsprüfung in62/65
Fällen; drei WarpDoc-Fälle werden abgelehnt, darunter `rotate-0000`. UVDoc
Median/p95 sind7.616568/24.219346px, deutlich schlechter als beide Kontrollen.
Native Kompositionen sind mit645.599507/1175.185577px schlechter als Framed.
Eine separat deklarierte, nur an einem vorhergesagten UVDoc-Gitter ausgerichtete
Parameterorientierung ändert diese Ergebnisse nicht. Keine Referenzwahl.

| Nutzerfall | v2 Framed Median/p95 | DocGeoNet Median/p95 |
|---|---:|---:|
| fold-0001 |0.002295 /0.007779 |0.002833 /0.020714 |
| random-0000 |0.005897 /0.011588 |0.006136 /0.013576 |
| random-0001 |0.001522 /0.003759 |0.003299 /0.007346 |
| rotate-0000 |0.005297 /0.080897 |abgelehnt; Strafwert1 /1 |
| rotate-0001 |undefiniert, null gemeinsame Queries |ebenfalls undefiniert |

Das sind dieselben sparse, dimensionslosen Textpunkt-Proxys wie zuvor, keine
dichte Geometrie-Groundtruth. Dass der Fold-Median gegenüber Balanced etwas
sinkt, verdeckt nicht den schlechteren Framed-Vergleich oder die schlechteren
Fehlerausläufer. Daher **keine Übernahme**. Die
[fünf verlustfreien Modellvergleiche](examples/raw-scanner-v4/docgeonet.md)
zeigen auch die Ablehnung, statt sie durch ein Ersatzbild zu verstecken.
Auch DocGeoNet bleibt wegen restriktiver NC-/Attributions-/Share-Alike-Lizenz
außerhalb des Produktionspakets.

### Gemessene Druckzeilen statt erfundener Textur

[Festes OCR-/Spline-Protokoll](raw-v4-textlines-protocol.md). Tesseract gruppiert
Wörter nur für die Analyse; gemessen werden tatsächliche dunkle Komponenten
im Original-RGB-basierten Analysescann. Ganze Zeilen werden wechselseitig
zurückgehalten, bevor eine randtreue kleine Korrektur erlaubt wird. Keine
erkannten Zeichen gelangen in das Ergebnisbild. Zwölf synthetische Tests
prüfen Einheiten, Cross-Fit, Fallbacks und Komposition.

Der dritte, getrennte Offline-Lauf ist vollständig auf allen65 Fällen
eingefroren und ausgewertet. Die beiden zuvor unterbrochenen Teilbestände
bleiben unverändert erhalten und sind keine vollständigen Experimente.
Tesseract5.5.4 und die englischen Sprachdaten sind mit ihren Datei-SHAs im
Freeze erfasst; die Analyseauflösung bleibt die vorher festgelegte1200px.

Nur UVDoc`00046` besteht die Annahmeregel:11 gemessene Zeilen/81 Punkte,
Cross-Fit-RMS2.1300→1.7383px und1.9100→1.5587px. Das reicht dennoch nicht
für bessere tatsächliche Geometrie: UVDoc Median/p95 verschlechtert sich von
Framed4.770169/15.214752 auf4.772356/15.446808px. Die übrigen64 Fälle,
einschließlich **aller fünf genannten WarpDoc-Fälle**, bleiben exakt Framed.
Bei `random-0001` werden zwar14 Zeilen/111 Punkte gemessen, aber der
wechselseitige Zeilentest scheitert. Bei den anderen vier Nutzerfällen fehlen
ausreichend verlässliche Messungen. Keine Schwellenlockerung, kein Faltenfix,
keine Übernahme in den benutzbaren Lokalisierungsmodus.

Der unabhängige feste Geometriescorer reproduziert alle65 Fälle sowie50
gespeicherte Original-RGB-/Supportmasken-Replays. Das bestätigt Ausführung und
Texturtreue, nicht die visuelle Qualität oder Richtigkeit erkannter Zeilen.

## Nachweisstruktur und unveränderte Rohtextur-Regel

Der Lokalisierungsbestand liegt in
`artifacts/raw-v4-localization/regression-v2`. Der ursprüngliche abgebrochene
56-Fall-Bestand bleibt als `regression-v1` erhalten. Der neue vollständige
Bestand besitzt:

- unveränderte Kontrollgitter, alle65 Vorhersageentscheidungen und Source-SHAs;
- unabhängig wiederholte feste Dense-/Sparse-Messungen samt undefinierten Fällen;
- exakte Original-RGB-/Fotogrenzenmasken-Replays der gespeicherten Ergebnisse;
-65 exakte Selector-/Diagnose-Replays und129 exakte gültige Kontrollgitter
  plus dieselbe explizite Ablehnung des130. Kontrollarms;
- Live-CUDA-Gleichheit der vollständigen fünf vorhergesagten Koordinatenfelder
  mit der archivbasierten Auswahl, nicht bloß bestandene synthetische Tests.

[Veröffentlichter Teilbestand](data/raw-scanner-v4/localization/export-manifest.json):
alle65 Kontroll-/Localized-Gitter, Masken und Messungen; verlustfreie Scans für
die fünf Nutzerfälle. Der Export bezeichnet sich ausdrücklich als Teilbestand;
das originale Freeze-Manifest wird nicht als vollständig mitkopiertes Archiv
ausgegeben. Checkpoints, Trainingskorpora und Zugangsdaten werden nicht publiziert.

Jedes endgültige Bild entsteht weiterhin durch **eine** bilineare Abtastung
des unveränderten, EXIF-orientierten hochauflösenden Original-RGBs. Zwischenbilder
sind nur Analyse. Keine Weißrechnung, Beleuchtungskorrektur, generierte Textur,
Schriftrekonstruktion, Denoising oder Wiederherstellung unsichtbarer Papierstellen.
Die verwendeten65 Fälle sind konsumierte Entwicklung/Regression mit möglicher
Überlappung zum Vortraining, kein unabhängiger Generalisierungs-/SOTA-Nachweis.

## Reproduzierbare Kontrollbefunde

Der zusätzliche [Kontroll-Teilbestand](data/raw-scanner-v4/controls/export-manifest.json)
enthält die unveränderten65-Fall-Scoreberichte aller sechs Kontrollserien,
ihre originalen Freeze-Belege sowie die Gitter, Ablehnungen und gespeicherten
verlustfreien Ergebnisse der fünf Nutzerfälle. Wie beim Lokalisierungsexport
ist das **keine vollständige Kopie** der ursprünglichen lokalen Experimente.
Modellgewichte und Fotokorpora sind nicht enthalten.

Zusätzlich zu den Rohtexturreplays wurden alle65 Lokalisierungsentscheidungen
und alle65 OCR-Geometrieentscheidungen aus ihren gespeicherten Eingaben exakt
nachvollzogen. Der OCR-Replay zertifiziert ausdrücklich nicht Tesseract oder
die Richtigkeit der gemessenen Druckkomponenten. Die sieben offiziellen
DocTr- und neun DocGeoNet-Quelldateien sowie Checkpointidentitäten wurden
unabhängig anhand gespeicherter offizieller Antworten nachgehasht.

Die gezielte Testgruppe für neue Geometrie, Rohscanner, Guards und beide
GeoTr-Darstellungen besteht174 Tests; die zusätzlichen18 DocGeoNet-Tests
bestehen ebenfalls. In der wiederhergestellten CPU-VM meldet Torch `NO AVX`;
ein minimaler Conv2d-Test reproduziert den oneDNN-Fehler. Der Testlauf nutzt
daher explizit native CPU-Faltungen, ohne Produktionscode oder CUDA-Inferenz
zu ändern. Ein breiter Gesamtsuite-Versuch wurde bei einer Umgebungswiederherstellung
unterbrochen und ist **kein** Nachweis einer vollständig bestandenen Gesamtsuite.
