"""Explicit asset fetch for NON-COMMERCIAL DocScanner research; see LICENSE.md."""

import argparse
from pathlib import Path

from scripts.download_docres_models import download


BASE = "https://huggingface.co/spaces/PuristanLabs1/DocScanner/resolve/664f58e006499379e752987dc562428917c702f3/model_pretrained/"
MODELS = {
    "DocScanner-L.pth": (
        "DocScanner-L.pth", 29328510,
        "1d907965aa5d8e99ea8d0891fb66d13bc4f23838547bac6f568d01d480ff8c8a",
    ),
    "seg.pth": (
        "seg.pth", 4715923,
        "cb79fdec55a5ed435dc74d8112aa9285d8213bae475022f711c709744fb19dd4",
    ),
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/models"))
    args = parser.parse_args()
    for name in MODELS:
        download(args.directory, name, models=MODELS, base=BASE)
