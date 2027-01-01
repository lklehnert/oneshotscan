"""Recover and verify fixture models from the previous generated Linux package."""

import hashlib
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

source, destination = map(Path, sys.argv[1:])
destination.mkdir(exist_ok=True)
binary = source / "oneshotscan"
receipt = json.loads((source / "training.json").read_text())
section_pattern = re.compile(r"\s*\[\s*(\d+)\]\s+\S+\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+).*\Z")
sections = {}
for line in subprocess.check_output(["readelf", "-WS", binary], text=True).splitlines():
    if match := section_pattern.fullmatch(line):
        number, address, offset, size = match.groups()
        sections[number] = tuple(int(value, 16) for value in (address, offset, size))

symbols = {}
for line in subprocess.check_output(["readelf", "-Ws", binary], text=True).splitlines():
    fields = line.split()
    if len(fields) == 8 and fields[3] == "OBJECT" and fields[7].startswith("ONESHOTSCAN_"):
        symbols[fields[7]] = (int(fields[1], 16), int(fields[2], 0), fields[6])

with binary.open("rb") as handle:
    for name, symbol in (("uvdoc", "ONESHOTSCAN_GRID"), ("mbd", "ONESHOTSCAN_PAPER")):
        address, size, section = symbols[symbol]
        base, offset, section_size = sections[section]
        relative = address - base
        if not (size > 0 and 0 <= relative <= section_size - size):
            raise ValueError(f"Invalid section range for {symbol}")

        handle.seek(offset + relative)
        data = handle.read(size)
        digest = hashlib.sha256(data).hexdigest()
        expected = receipt["models"][name]["onnx_sha256"]
        if digest != expected:
            raise ValueError(f"Model hash mismatch for {name}: {digest}")

        (destination / f"{name}.onnx").write_bytes(data)
        print(f"{name}: {size:,} bytes, sha256={digest}")

shutil.copyfile(source / "training.json", destination / "training.json")
