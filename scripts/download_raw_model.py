"""Explicit, hash-pinned download; inference itself never uses the network."""

import argparse
import hashlib
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen


URL = (
    "https://raw.githubusercontent.com/tanguymagne/UVDoc/"
    "4c9b82b537057aff2526e6dd118a847cdd072e82/model/best_model.pkl"
)
SHA256 = "7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23"
SIZE = 32158393


def download(path):
    path = Path(path)
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Existing file has unexpected hash; refusing to overwrite")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            digest, count = hashlib.sha256(), 0
            with urlopen(URL, timeout=60) as response:
                while chunk := response.read(1024 * 1024):
                    count += len(chunk)
                    if count > SIZE:
                        raise ValueError("Download exceeded pinned model size")
                    digest.update(chunk)
                    output.write(chunk)
        if count != SIZE or digest.hexdigest() != SHA256:
            raise ValueError("Downloaded model failed size/SHA256 verification")
        # Atomic no-overwrite publish, even if another process created path.
        os.link(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="artifacts/models/uvdoc.pkl")
    args = parser.parse_args()
    download(args.output)
    print(f"Verified {args.output}: {SHA256}")
