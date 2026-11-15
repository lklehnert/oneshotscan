# Anderer Geometrieprior: DocGeoNet, alle fünf Fälle

**Forschungskontrolle, kein empfohlenes Upgrade.** Alle PNGs sind die
gespeicherten verlustfreien Original-RGB-Abtastungen. Ablehnungen werden
nicht durch scheinbar erfolgreiche Ersatzbilder verdeckt. Positive
Jacobians garantieren weder Papierisolation noch richtige Entzerrung.

Die zweite DocGeoNet-Spalte richtet ausschließlich die vorhergesagte
Parameterorientierung an einem ebenfalls vorhergesagten UVDoc-Gitter aus;
keine Referenzsuche, keine Koordinatenmischung und kein Texturmodell.

[Lokalisierungsvergleich](gallery.md) · [Einordnung](../../raw-scanner-v4-research.md)

## fold-0001

| v2 Framed | DocGeoNet | DocGeoNet, vorhergesagter Chart |
|---|---|---|
| [![framed](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/fold-0001/framed/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/fold-0001/framed/scan.png) | [![docgeonet](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/fold-0001/docgeonet/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/fold-0001/docgeonet/scan.png) | [![docgeonet-uvdoc-chart](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/fold-0001/docgeonet-uvdoc-chart/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/fold-0001/docgeonet-uvdoc-chart/scan.png) |

## rotate-0000

| v2 Framed | DocGeoNet | DocGeoNet, vorhergesagter Chart |
|---|---|---|
| [![framed](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0000/framed/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0000/framed/scan.png) | Abgelehnt: Predicted grid has folded, mirrored or degenerate cells | Abgelehnt: Predicted grid has folded, mirrored or degenerate cells |

## rotate-0001

| v2 Framed | DocGeoNet | DocGeoNet, vorhergesagter Chart |
|---|---|---|
| [![framed](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0001/framed/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0001/framed/scan.png) | [![docgeonet](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0001/docgeonet/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0001/docgeonet/scan.png) | [![docgeonet-uvdoc-chart](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0001/docgeonet-uvdoc-chart/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/rotate-0001/docgeonet-uvdoc-chart/scan.png) |

## random-0000

| v2 Framed | DocGeoNet | DocGeoNet, vorhergesagter Chart |
|---|---|---|
| [![framed](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0000/framed/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0000/framed/scan.png) | [![docgeonet](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0000/docgeonet/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0000/docgeonet/scan.png) | [![docgeonet-uvdoc-chart](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0000/docgeonet-uvdoc-chart/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0000/docgeonet-uvdoc-chart/scan.png) |

## random-0001

| v2 Framed | DocGeoNet | DocGeoNet, vorhergesagter Chart |
|---|---|---|
| [![framed](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0001/framed/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0001/framed/scan.png) | [![docgeonet](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0001/docgeonet/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0001/docgeonet/scan.png) | [![docgeonet-uvdoc-chart](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0001/docgeonet-uvdoc-chart/scan.png)](../../data/raw-scanner-v4/controls/docgeonet/warpdoc/random-0001/docgeonet-uvdoc-chart/scan.png) |

## Grenzen und Quellen

rotate-0001 besitzt null gemeinsame SIFT-Korrespondenzen; ein sparse
Geometriefehler ist dort undefiniert. Gemessene Maskenübereinstimmung
ist Selbstkonsistenz, nicht Segmentierungs-Groundtruth. Keine visuelle
Abnahme durch die automatischen Audits; konsumierte Regression, kein
unabhängiger Generalisierungsnachweis.

[WarpDoc-Attribution](../../raw-scanner-v2.md) ·
[DocGeoNet-Herkunft und restriktive Forschungs-Lizenz](../../../research/docgeonet_v4/README.md)
