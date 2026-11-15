# Raw scanner: fixed examples and failure cases

[Method, protocol and limitations](../../raw-scanner.md). All images are lossless PNG; click through for original resolution. No whitening or learned/generated texture. Input is always first.

## Three existing development compositions

**Not untouched phone photos or an independent holdout.** Both new framing variants are retained; full-frame analysis fails badly with this much background. Auto framing is experimental, not the default. The deep fold is worse than old C4 in the matched geometry score. [All scores and transforms](../../data/raw-scanner-v1/gallery/report.json).

### 08_00010_1

| Original input | Old C4 raw scan | New experimental auto crop | New full frame (failure) |
|---|---|---|---|
| ![Input](../content-cyclic-native-v1/08_00010_1-input.png) | ![Old C4](../content-cyclic-native-v1/cyclic-08_00010_1-scan.png) | ![New auto](../../data/raw-scanner-v1/gallery/08_00010_1-auto/scan.png) | ![New none](../../data/raw-scanner-v1/gallery/08_00010_1-none/scan.png) |

[Auto grid/mask/receipt](../../data/raw-scanner-v1/gallery/08_00010_1-auto/) · [Full-frame grid/mask/receipt](../../data/raw-scanner-v1/gallery/08_00010_1-none/)

### 08_00018_1

| Original input | Old C4 raw scan | New experimental auto crop | New full frame (failure) |
|---|---|---|---|
| ![Input](../content-cyclic-native-v1/08_00018_1-input.png) | ![Old C4](../content-cyclic-native-v1/cyclic-08_00018_1-scan.png) | ![New auto](../../data/raw-scanner-v1/gallery/08_00018_1-auto/scan.png) | ![New none](../../data/raw-scanner-v1/gallery/08_00018_1-none/scan.png) |

[Auto grid/mask/receipt](../../data/raw-scanner-v1/gallery/08_00018_1-auto/) · [Full-frame grid/mask/receipt](../../data/raw-scanner-v1/gallery/08_00018_1-none/)

### 10_00041_1

| Original input | Old C4 raw scan | New experimental auto crop | New full frame (failure) |
|---|---|---|---|
| ![Input](../content-cyclic-native-v1/10_00041_1-input.png) | ![Old C4](../content-cyclic-native-v1/cyclic-10_00041_1-scan.png) | ![New auto](../../data/raw-scanner-v1/gallery/10_00041_1-auto/scan.png) | ![New none](../../data/raw-scanner-v1/gallery/10_00041_1-none/scan.png) |

[Auto grid/mask/receipt](../../data/raw-scanner-v1/gallery/10_00041_1-auto/) · [Full-frame grid/mask/receipt](../../data/raw-scanner-v1/gallery/10_00041_1-none/)

## Four fixed benchmark indices (chosen before scoring)

These use measured real paper geometry with composited texture/background. Full-frame is the default and the favorable aggregate benchmark result; the auto-crop ablation has catastrophic tail failures. [Full 50 results](../../data/raw-scanner-v1/fullframe/report.json) · [Auto 50 results](../../data/raw-scanner-v1/auto/report.json). No reference orientation is applied to the images shown.

### 00001

| Input | Same predicted corners only | New full-frame nonlinear | Experimental auto crop |
|---|---|---|---|
| ![Input](fullframe/00001/input.png) | ![Homography](fullframe/00001/same-corners.png) | ![Raw full](fullframe/00001/scan.png) | ![Raw auto](auto/00001/scan.png) |

### 00016

| Input | Same predicted corners only | New full-frame nonlinear | Experimental auto crop |
|---|---|---|---|
| ![Input](fullframe/00016/input.png) | ![Homography](fullframe/00016/same-corners.png) | ![Raw full](fullframe/00016/scan.png) | ![Raw auto](auto/00016/scan.png) |

### 00023

| Input | Same predicted corners only | New full-frame nonlinear | Experimental auto crop |
|---|---|---|---|
| ![Input](fullframe/00023/input.png) | ![Homography](fullframe/00023/same-corners.png) | ![Raw full](fullframe/00023/scan.png) | ![Raw auto](auto/00023/scan.png) |

### 00041

| Input | Same predicted corners only | New full-frame nonlinear | Experimental auto crop |
|---|---|---|---|
| ![Input](fullframe/00041/input.png) | ![Homography](fullframe/00041/same-corners.png) | ![Raw full](fullframe/00041/scan.png) | ![Raw auto](auto/00041/scan.png) |
