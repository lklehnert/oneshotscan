# V4-Folgeexperimente: Bildvergleich

[Messungen und Reproduktion](../../raw-v4-followup.md)

Die Reihen verwenden jeweils dasselbe Originalfoto. Die PNG-Streifen sind
verkleinerte Vergleiche. Oben bleibt das V4-Gitter fest; unten bleibt der Rand
fest, während sich das Gitterinnere der Kandidaten ändern kann. Keine
Generierung von Text, keine Wiederherstellung verdeckter Pixel.

## Beleuchtung auf den Originalfotos

Die erste Spalte ist unbearbeitet. Die letzte Spalte nutzt den Schalter für
deutliche Abdunklung oder Schatten; wenn er nicht auslöst, ist sie exakt roh.
Die Bilder allein belegen keine photometrische Richtigkeit.

### fold-0001

![Beleuchtungsarme auf fold-0001](real-fold-0001.png)

Ohne Verkleinerung: [Rohscan](fold-0001-raw-full.png) ·
[Neutral geglättet](fold-0001-neutral-smoothed-full.png)

### random-0000

![Beleuchtungsarme auf random-0000](real-random-0000.png)

### random-0001

![Beleuchtungsarme auf random-0001](real-random-0001.png)

### rotate-0000

![Beleuchtungsarme auf rotate-0000](real-rotate-0000.png)

### rotate-0001

![Beleuchtungsarme auf rotate-0001](real-rotate-0001.png)

## Beleuchtung mit bekannter unbeschatteter Referenz

Nur diese künstlichen Beleuchtungsfelder haben eine pixelgenaue Referenz.
Weiß an den gleichen ausgesparten Stellen ist die fest vorgegebene
Ungültigkeitsmaske, keine Schattenkorrektur.

![Synthetischer harter Schatten](synthetic-fold-0001-hard-shadow.png)

![Synthetischer Farbstich](synthetic-random-0000-colored-cast.png)

## Geometrie bei festem V4-Rand

Die beiden neuen Arme werden nicht übernommen. Die Ablehnung des fehlenden
Balanced-Gitters bei `rotate-0001` führt in beiden Armen zum exakten Rückfall
auf V4.

![Geometriearme auf fold-0001](geometry-fold-0001.png)

![Geometriearme auf random-0000](geometry-random-0000.png)

![Geometriearme auf random-0001](geometry-random-0001.png)

![Geometriearme auf rotate-0000](geometry-rotate-0000.png)

![Geometriearme auf rotate-0001](geometry-rotate-0001.png)
