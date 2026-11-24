#!/usr/bin/env python3
"""One-time conversion of the published geometry weights. Not a scanner."""

import argparse
import hashlib
from pathlib import Path
from types import ModuleType
from urllib.request import urlopen

import torch
from torch import nn
from torch.nn import functional as F


UV_DOC = "https://raw.githubusercontent.com/tanguymagne/UVDoc/4c9b82b537057aff2526e6dd118a847cdd072e82"
DOC_RES = (
    "https://raw.githubusercontent.com/ZZZHANG-jx/DocRes/"
    "d3e3a18c7c7ad10e4615ca2eb6a10f83128d8560/data/MBD/model/deep_lab_model"
)
SOURCES = {
    "uvdoc": (
        f"{UV_DOC}/model.py",
        "320f460edc54cf830dfdd9788dfbc1b96a836429b64ed6078a30582be6f59e42",
    ),
    "aspp": (
        f"{DOC_RES}/aspp.py",
        "caf846f6bdca7db3427565cd99f39a6a0b0fecbc3f9a6c295c970a9caf2eb8fd",
    ),
    "decoder": (
        f"{DOC_RES}/decoder.py",
        "8d9fb253c36638b9d849a8606df59aa913f018751e96c1e4bcfe4a8e7dff907e",
    ),
    "resnet": (
        f"{DOC_RES}/backbone/resnet.py",
        "159d46ccdfb3bd2d4c8cfeff330ac0ce100ed7079078cd3f4d95b453c615271f",
    ),
}
MODELS = {
    "uvdoc": "7e90861b8a516eb4bc51f84bd889cb77275743d2d1d3ca8091951ec9f2b7da23",
    "mbd": "7c2dc15a6b0e613adf7c3a794891f44caef544b92c5898ac610ae689e9cd9085",
}


def load_definition(name):
    url, expected = SOURCES[name]
    with urlopen(url, timeout=30) as response:
        source = response.read(64 * 1024 + 1)

    if len(source) > 64 * 1024 or hashlib.sha256(source).hexdigest() != expected:
        raise ValueError(f"Upstream source failed SHA-256 verification: {url}")

    # Single-image inference uses ordinary BatchNorm. The model initializers
    # below load pinned local checkpoints, so no pretrained loader is needed.
    code = source.decode("utf-8").replace(
        "from model.deep_lab_model.sync_batchnorm.batchnorm import SynchronizedBatchNorm2d",
        "from torch.nn import BatchNorm2d as SynchronizedBatchNorm2d",
    )
    if name == "resnet":
        prefix, unused = code.split("    def _load_pretrained_model(self):", 1)
        _, factory = unused.split("\ndef ResNet101(", 1)
        code = prefix + "\ndef ResNet101(" + factory
        code = code.replace("import torch.utils.model_zoo as model_zoo\n", "")

    module = ModuleType(name)
    exec(compile(code, url, "exec"), module.__dict__)
    return module


def export(name, weights, output):
    with weights.open("rb") as source:
        if hashlib.file_digest(source, "sha256").hexdigest() != MODELS[name]:
            raise ValueError(f"Unexpected upstream SHA-256: {weights}")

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


def make_grid(weights):
    UVDocnet = load_definition("uvdoc").UVDocnet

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
    ASPP = load_definition("aspp").ASPP
    Decoder = load_definition("decoder").Decoder
    ResNet101 = load_definition("resnet").ResNet101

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
