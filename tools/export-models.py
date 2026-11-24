#!/usr/bin/env python3
"""One-time conversion of the published geometry weights. Not a scanner."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = "63eddb911cfe053a82df55ff5ac8a96c414e62c9"
VENDOR = "src/oneshotscan/_vendor"
SOURCES = [f"{VENDOR}/uvdoc.py"] + [
    f"{VENDOR}/docres/{name}.py" for name in ("resnet", "aspp", "decoder")
]
MODELS = {
    "uvdoc": "7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23",
    "mbd": "7c2dc15a6b0e613adf7c3a794891f44caef544b92c5898ac610ae689e9cd9085",
}


def export(name, weights, output):
    with weights.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != MODELS[name]:
            raise ValueError(f"Unexpected upstream SHA-256: {weights}")

    with TemporaryDirectory() as temporary:
        # Only the four pinned model definitions are read from history. No
        # legacy scanner is imported, and no Python is used during scanning.
        for path in SOURCES:
            destination = Path(temporary) / path
            destination.parent.mkdir(parents=True, exist_ok=True)

            with destination.open("wb") as stream:
                subprocess.run(
                    ["git", "show", f"{ARCHIVE}:{path}"],
                    cwd=ROOT,
                    check=True,
                    stdout=stream,
                )

        sys.path.insert(0, str(Path(temporary) / "src"))
        try:
            if name == "uvdoc":
                model, shape = make_grid(weights), (1, 3, 712, 488)
            else:
                model, shape = make_mask(weights), (1, 3, 448, 448)

            output.parent.mkdir(parents=True, exist_ok=True)
            torch.onnx.export(
                model.eval(),
                torch.zeros(shape),
                str(output),
                input_names=["rgb"],
                output_names=["grid" if name == "uvdoc" else "paper"],
                opset_version=17,
                dynamo=False,
            )
        finally:
            sys.path.pop(0)


def make_grid(weights):
    from oneshotscan._vendor.uvdoc import UVDocnet

    class Grid(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = UVDocnet(num_filter=32, kernel_size=5)

        def forward(self, rgb):
            return self.model(rgb)[0]

    wrapper = Grid()
    payload = torch.load(weights, map_location="cpu", weights_only=True)
    wrapper.model.load_state_dict(payload["model_state"])
    return wrapper


def make_mask(weights):
    from oneshotscan._vendor.docres.aspp import ASPP
    from oneshotscan._vendor.docres.decoder import Decoder
    from oneshotscan._vendor.docres.resnet import ResNet101

    class Mask(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = ResNet101(16, nn.BatchNorm2d, pretrained=False)
            self.aspp = ASPP("resnet", 16, nn.BatchNorm2d)
            self.decoder = Decoder(1, "resnet", nn.BatchNorm2d)

        def forward(self, rgb):
            high, low = self.backbone(rgb)
            prediction = self.decoder(self.aspp(high), low)
            return F.interpolate(
                prediction, size=(448, 448), mode="bilinear", align_corners=True
            )

    with torch.device("meta"):
        model = Mask()

    payload = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    state = {k.removeprefix("module."): v for k, v in payload["model_state"].items()}
    model.load_state_dict(state, assign=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = False
    torch.backends.nnpack.set_flags(False)
    export(args.model, args.checkpoint, args.output)
