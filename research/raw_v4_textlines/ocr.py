"""Offline word/line grouping; actual baseline measurements come from ink."""

import csv
import io
import os
import subprocess

import cv2
import numpy as np
from PIL import Image


TESSDATA_DIRECTORY = "/usr/share/tesseract/tessdata"


def recognize(image):
    buffer = io.BytesIO()
    Image.fromarray(np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)).save(
        buffer, format="PNG"
    )
    environment = dict(
        os.environ,
        OMP_THREAD_LIMIT="2",
        TESSDATA_PREFIX=TESSDATA_DIRECTORY,
    )
    process = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "3", "tsv"],
        input=buffer.getvalue(),
        capture_output=True,
        timeout=60,
        check=True,
        env=environment,
    )
    if len(process.stdout) > 2 * 1024 * 1024:
        raise ValueError("OCR metadata exceeded2MiB budget")

    rows = csv.DictReader(io.StringIO(process.stdout.decode("utf-8")), delimiter="\t")
    return [
        row
        for row in rows
        if row["level"] == "5"
        and float(row["conf"]) >= 70
        and len(row["text"].strip()) >= 2
    ]


def ink_baseline(gray, word):
    left, top, width, height = (
        int(word[key]) for key in ("left", "top", "width", "height")
    )
    crop = gray[top : top + height, left : left + width]
    if min(crop.shape, default=0) < 3 or np.ptp(crop) < 25:
        return None

    _, ink = cv2.threshold(crop, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    _, _, stats, _ = cv2.connectedComponentsWithStats(ink, 8)
    characters = stats[1:]
    characters = characters[
        (characters[:, cv2.CC_STAT_HEIGHT] >= 0.5 * height)
        & (characters[:, cv2.CC_STAT_WIDTH] <= 0.8 * width)
        & (characters[:, cv2.CC_STAT_AREA] >= 3)
    ]
    if len(characters) < 3:
        return None

    bottoms = characters[:, cv2.CC_STAT_TOP] + characters[:, cv2.CC_STAT_HEIGHT] - 1
    return left + (width - 1) / 2, top + float(np.median(bottoms))


def observations(image, words):
    height, width = image.shape[:2]
    gray = cv2.cvtColor(np.rint(image * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    lines = {}
    for word in words:
        point = ink_baseline(gray, word)
        if point is not None:
            key = tuple(word[name] for name in ("block_num", "par_num", "line_num"))
            lines.setdefault(key, []).append(point)

    points, groups = [], []
    for line in lines.values():
        line = np.asarray(line)
        if len(line) < 5 or np.ptp(line[:, 0]) < 0.35 * (width - 1):
            continue

        points.extend(line)
        groups.extend([len(set(groups))] * len(line))

    xy = np.asarray(points, dtype=float).reshape(-1, 2)
    return xy / [width - 1, height - 1], xy[:, 1], np.asarray(groups, dtype=int)
