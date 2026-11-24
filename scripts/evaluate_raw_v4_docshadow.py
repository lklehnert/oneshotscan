"""Compare a pinned external DocShadow export on the same real test pairs."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.lighting.illumination import srgb_to_linear
from research.raw_v4_methods.intrinsic import render_field
from scripts.evaluate_raw_v4_intrinsic import measures, paired_inputs, summarize
from scripts.evaluate_raw_v4_regional import EXTERNAL, sha256


MODEL_SHA256 = "8c09b9320a0fb3c53806cdf9cb8410b3706c77caed81f4ec1cb0bf2cbd14b049"


def prepare(image, edge):
    """Keep aspect and pad to the encoder's stride without invented white fill."""
    height, width = image.shape[:2]
    scale = min(1, edge / max(height, width))
    h, w = max(1, round(height * scale)), max(1, round(width * scale))
    small = cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)
    # Area weights can sum to just over one for saturated float32 samples.
    np.clip(small, 0, 1, out=small)
    padded = np.pad(small, ((0, -h % 16), (0, -w % 16), (0, 0)), mode="edge")
    tensor = np.ascontiguousarray(padded.transpose(2, 0, 1)[None], dtype=np.float32)
    return small, tensor


def ratios(small, restored):
    """Estimate a bounded light-only arm from the external model's RGB change."""
    linear = srgb_to_linear(small)
    proposed = srgb_to_linear(restored)
    floor = 0.018
    residual = np.log(np.maximum(proposed, floor)) - np.log(np.maximum(linear, floor))
    reliable = np.clip((linear.mean(axis=-1) - floor) / 0.13, 0, 1)
    mass = cv2.GaussianBlur(reliable, (0, 0), 1.3)
    smooth = cv2.GaussianBlur(
        np.clip(residual, -0.7, 1.8) * reliable[..., None], (0, 0), 1.3
    )
    return smooth / np.maximum(mass[..., None], 0.10)


def restore(session, image, edge):
    small, tensor = prepare(image, edge)
    (result,) = session.run(["result"], {"image": tensor})
    if result.shape != tensor.shape or not np.isfinite(result).all():
        raise ValueError("Unexpected DocShadow export output")

    h, w = small.shape[:2]
    predicted = np.clip(result[0, :, :h, :w].transpose(1, 2, 0), 0, 1)
    size = tuple(image.shape[1::-1])
    direct = np.clip(cv2.resize(predicted, size, interpolation=cv2.INTER_LINEAR), 0, 1)
    gain = cv2.resize(ratios(small, predicted), size, interpolation=cv2.INTER_LINEAR)
    field = render_field(image, np.ones(image.shape[:2], dtype=bool), gain)
    return {
        "raw": image,
        "docshadow-direct": direct,
        "docshadow-field": field.corrected,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=tuple(EXTERNAL))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pairs", type=Path, default=Path("data/paired-shadow-research")
    )
    parser.add_argument("--edge", type=int, default=512)
    args = parser.parse_args()
    if not 128 <= args.edge <= 1200:
        parser.error("--edge must be between 128 and 1200")

    digest = sha256(args.model)
    if digest != MODEL_SHA256:
        raise ValueError("Expected the pinned public SD7K ONNX export")

    import onnxruntime as ort

    cv2.setNumThreads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(args.model), sess_options=options, providers=["CPUExecutionProvider"]
    )
    args.output.mkdir(parents=True, exist_ok=False)

    records = []
    for case, photo, target, shadow in paired_inputs(args.split, args.pairs):
        eligible = np.ones(shadow.shape, dtype=bool)
        scores = measures(restore(session, photo, args.edge), target, eligible, shadow)
        clean = measures(restore(session, target, args.edge), target, eligible)
        records.append({"case": case, "scores": scores, "clean": clean})
        print(case, flush=True)

    write_json(
        args.output / "report.json",
        {
            "split": args.split,
            "evaluation": "independent SD7K-trained DocShadow ONNX export",
            "weights": {str(args.model): digest},
            "options": {"input_edge": args.edge, "onnxruntime": ort.__version__},
            "macro": summarize(records, "scores"),
            "clean": summarize(records, "clean"),
            "per_case": records,
        },
    )


if __name__ == "__main__":
    main()
