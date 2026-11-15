# Raw-scanner-v1 evidence index

`raw-scanner-v1/` records completed CPU runs of the published pinned UVDoc model,
without training. See [the full explanation](../raw-scanner.md) before interpreting
the numbers. In particular, neither benchmark nor native-gallery results are
claimed to be a new unseen holdout or a replacement for the historical full126
development protocol.

- `fullframe/report.json`: all 50 images, full-frame analysis; recommended default.
- `auto/report.json`: identical 50 with experimental contrast framing, including
  catastrophic failures. No images dropped. **Not** the default configuration.
- `gallery/report.json`: matched comparison of the old saved C4 map, full-frame
  UVDoc, and contrast-cropped UVDoc, with native annotation compositions recorded.
- Every scored grid and per-node error array is retained as NPZ.
- `benchmark-receipt.json`, `native-receipt.json`: exact public data member hashes.
- `replay.json`: independent, weights-free checks loading the persisted maps;
  decoded source hash, quantized PNG pixels and masks must all match exactly.
- `tests.log`: final targeted regression run, not a full repository test claim.
- `manifest.json`: SHA256 and sizes of the packaged evidence and gallery images.

The original experiment diagnostics used the string
`published-uvdoc-full-frame-raw-v1` even for experimental auto crops. Their
`analysis_crop_mode` and crop rectangle are authoritative. Current code corrects
that label to `published-uvdoc-raw-v1`; no numerical algorithm is changed by it.
Images were not automatically reoriented using evaluation references.

Source photographs and raw texture are licensed/provided by the upstream UVDoc
dataset; existing native examples are repository development compositions.
Source and attribution links are retained in the download receipts and existing
dataset documentation. Dataset images are examples, not software licensed by
the UVDoc model's MIT license.

Packaging command: `python scripts/export_raw_evidence.py` after the artifact
paths named in that script have been populated. It refuses existing output
directories and runs no network/model inference.
