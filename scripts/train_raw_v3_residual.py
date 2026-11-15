#!/usr/bin/env python3
"""Prepare a frozen RGB-only anchor cache or run the predeclared CUDA experiment."""

import argparse

from research.raw_v3_residual.data import NativeTrainingCorpus
from research.raw_v3_residual.experiment import prepare_anchors, train


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "train"))
    parser.add_argument(
        "--data", default="/mnt/zentrale-storage/ciptmp/raw-v3-uvdoc-576"
    )
    parser.add_argument("--checkpoint", default="artifacts/models/uvdoc.pkl")
    parser.add_argument("--cache", default="artifacts/raw-v3-residual/anchors")
    parser.add_argument("--output", default="artifacts/raw-v3-residual/run-2000")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if args.action == "prepare":
        prepare_anchors(NativeTrainingCorpus(args.data), args.checkpoint, args.cache)
    else:
        train(args)


if __name__ == "__main__":
    main()
