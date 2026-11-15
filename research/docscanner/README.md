# DocScanner-L: isolated non-commercial research comparator

**Not MIT, not part of the installed `oneshotscan` package or default CLI.**
Copyright Hao Feng 2024. See [the complete license](LICENSE.md): academic
research/personal/non-profit use only without direct or indirect commercial
advantage. Commercial use requires prior written permission from the author.
Contributions building on this algorithm, including `adapter.py`, are provided
under those same terms. No permissive license tag from a mirror overrides this.

Source: <https://github.com/fh2019ustc/DocScanner>, exact commit
`54f6063a61a52e4ce4012832e943d1871a9c3c66`. Changes to upstream: relative imports,
removal of an unused torchvision import. `adapter.py` is new. No training, RGB
restoration, network calls, unsafe checkpoint loading or pretrained downloads
take place at inference. This geometry-only adapter omits the original final
native-output 3x3 coordinate blur; it retains the 288x288 field and uses the
documented OpenCV half-pixel resize rule. It is therefore an adapted research
comparison, not an exact score of the upstream complete pipeline.

Weights are pinned in `adapter.py`; mirror revision
`664f58e006499379e752987dc562428917c702f3` at
`https://huggingface.co/spaces/PuristanLabs1/DocScanner/resolve/REVISION/model_pretrained/`.
No model files are included in source. `DocScanner-L.pth`: 29,328,510 bytes;
`seg.pth`: 4,715,923 bytes. Hashes are checked **before** `weights_only=True` load,
and both networks must load strictly (unlike the upstream partial-key loader).

Run only when this non-commercial license is suitable:

```sh
PYTHONPATH=. python -m research.docscanner.fetch_models
PYTHONPATH=src:. python scripts/compare_raw_models.py --dataset uvdoc \
  --data data/raw-scan-benchmark --device cuda \
  --methods docscanner docscanner_coarse --output artifacts/NEW-research-run
```

The coarse variant samples the dense field onto a fixed endpoint 45x31 lattice
before grid validation. This is a fixed smooth low-frequency representation,
not a label-dependent fold repair. Dense failures remain in the dense results.
