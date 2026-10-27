"""Measure training-fit and held-out errors without changing native qualification."""

import argparse
import json

import cv2
import torch

from oneshotscan.evaluation.fit_gap import audit_fit_gap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--boundary", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--training-limit", type=int, default=128)
    arguments = parser.parse_args()
    torch.set_num_threads(2)
    cv2.setNumThreads(2)
    report = audit_fit_gap(**vars(arguments))
    print(
        json.dumps(
            {
                split: {
                    key: value for key, value in result.items() if key != "per_sample"
                }
                for split, result in report["splits"].items()
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
