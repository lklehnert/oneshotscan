"""Explicit bounded SHA256-pinned DocRes geometry/mask weights download.

The official DocRes README links this public Hugging Face Space mirror. Model
inference never downloads assets or executes the Space's application code.
"""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


REVISION = "e9d734906ea26ec569a8daeac0bfd14f495990ab"
BASE = (
    f"https://huggingface.co/spaces/qubvel-hf/documents-restoration/resolve/{REVISION}/"
)
MODELS = {
    "docres.pkl": (
        "checkpoints/docres.pkl",
        183260711,
        "1d6a89d754fe1e58ffd1865eab0ef3f03344798d39197b2d9a77ce4fbc8c02fd",
    ),
    "mbd.pkl": (
        "data/MBD/checkpoint/mbd.pkl",
        712981585,
        "7c2dc15a6b0e613adf7c3a794891f44caef544b92c5898ac610ae689e9cd9085",
    ),
}


def file_digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def download(directory, name, *, models=MODELS, base=BASE):
    member, size, expected = models[name]
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    if path.exists():
        if path.stat().st_size != size or file_digest(path) != expected:
            raise ValueError(f"Refusing to replace different existing weights: {path}")
        return
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as stream:
            temporary = Path(stream.name)
            digest, count = hashlib.sha256(), 0
            with urlopen(base + member, timeout=90) as response:
                while chunk := response.read(1024**2):
                    count += len(chunk)
                    if count > size:
                        raise ValueError("Response exceeds pinned model size")
                    digest.update(chunk)
                    stream.write(chunk)
        if count != size or digest.hexdigest() != expected:
            raise ValueError(f"Downloaded {name} size/hash mismatch")
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Verified {path}: {expected}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("artifacts/models"))
    parser.add_argument("--only", choices=["all", "mask", "geometry"], default="all")
    args = parser.parse_args()
    for name in MODELS:
        if args.only == "mask" and name != "mbd.pkl":
            continue
        if args.only == "geometry" and name != "docres.pkl":
            continue
        download(args.directory, name)
