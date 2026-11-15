"""Fetch a fixed category-stratified real-photo check, not the 3.9GB archive.

0000 in each category is development; 0001 confirmation. No score-based picking.
Explicit bounded HTTP ranges, ZIP member CRC and content SHA256 receipts.
"""

import argparse
import hashlib
from pathlib import Path
import zipfile
import zlib

from oneshotscan.data.io import write_json
from oneshotscan.data.remote_zip import RangeReader, WARPDOC_URL, read_member


CATEGORIES = ("curved", "fold", "incomplete", "perspective", "random", "rotate")


def fetch(root):
    root.mkdir(parents=True, exist_ok=True)
    receipt = []
    with RangeReader(url=WARPDOC_URL, budget_bytes=95 * 1024**2, timeout=90) as reader:
        with zipfile.ZipFile(reader) as archive:
            names = {
                f"WarpDoc/{kind}/{category}/{identifier}.jpg"
                for kind in ("image", "digital")
                for category in CATEGORIES
                for identifier in ("0000", "0001")
            }
            members = [x for x in archive.infolist() if x.filename in names]
            if len(members) != 24:
                raise ValueError(
                    "Expected exactly 12 photographs and 12 flat references"
                )
            for member in sorted(members, key=lambda x: x.header_offset):
                path = root.joinpath(*Path(member.filename).parts[1:])
                if path.exists():
                    data = path.read_bytes()
                else:
                    data = read_member(
                        archive, member.filename, maximum_bytes=30 * 1024**2
                    )
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(data)
                if len(data) != member.file_size or zlib.crc32(data) != member.CRC:
                    raise ValueError("Cached/downloaded dataset member changed")
                receipt.append(
                    {
                        "member": member.filename,
                        "bytes": len(data),
                        "sha256": hashlib.sha256(data).hexdigest(),
                    }
                )
        write_json(
            root / "receipt.json",
            {
                "url": WARPDOC_URL,
                "archive_size": reader.size,
                "etag": reader.etag,
                "charged_bytes": reader.charged_bytes,
                "members": receipt,
                "protocol": "All6categories,0000 development/0001 confirmation; fixed before scores. Published real-photo benchmark, not new independent capture.",
            },
        )
    print(f"Verified {len(receipt)} members", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("data/warpdoc-check-v2"))
    fetch(parser.parse_args().directory)
