"""Transfer the relative light of a captured blank page to known synthetic ink."""

import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import torch

from oneshotscan.lighting.illumination import linear_to_srgb, srgb_to_linear
from research.raw_v4_methods.intrinsic_model import MAX_LOG_GAIN
from research.raw_v4_methods.intrinsic_scenes import _document


SESSIONS = {"train": frozenset(f"{i:02d}" for i in range(8)), "dev": {"08", "10"}}


def read_captures(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_bytes())
    if set(manifest["excluded_test_sessions"]) != {"09", "11"}:
        raise ValueError("Expected exclusion of the frozen UVDoc50 evaluation sessions")

    captures = {split: [] for split in SESSIONS}
    seen = set()
    for row in manifest["sources"]:
        name, split = row["capture"], row["split"]
        if not re.fullmatch(r"\d{2}_\d{5}_1_0_0", name) or row["file"] != f"{name}.npz":
            raise ValueError("Unexpected blank capture filename")

        if split not in SESSIONS or name[:2] not in SESSIONS[split] or name in seen:
            raise ValueError("Blank capture overlap or wrong split")

        seen.add(name)
        file = root / row["file"]
        if hashlib.sha256(file.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Blank capture hash disagrees with receipt: {name}")

        with np.load(file, allow_pickle=False) as entry:
            rgb, paper = entry["photo"], entry["paper"]

        if (
            rgb.dtype != np.uint8
            or paper.dtype != bool
            or rgb.shape != (*paper.shape, 3)
            or not 0.05 < paper.mean() < 0.99
        ):
            raise ValueError(f"Invalid blank capture raster: {name}")

        captures[split].append((rgb, paper))

    if {key: len(rows) for key, rows in captures.items()} != {"train": 96, "dev": 24}:
        raise ValueError("Incomplete frozen capture corpus")

    return captures


def capture_light(photo, mask, edge):
    """Approximate transmission relative to a high diffuse-paper percentile.

    Camera processing and blank stock are baked into the capture, so this is
    a proxy rather than measured incident irradiance. Brightest samples define
    the gauge, and anything brighter is not supervised as a negative gain.
    """
    data = srgb_to_linear(photo.astype(np.float32) / 255)
    weights = mask.astype(np.float32)
    coverage = cv2.resize(weights, (edge, edge), interpolation=cv2.INTER_AREA)
    average = cv2.resize(
        data * weights[..., None], (edge, edge), interpolation=cv2.INTER_AREA
    )
    average /= np.maximum(coverage[..., None], 0.005)
    paper = coverage >= 0.5
    interior = cv2.erode(np.uint8(coverage >= 0.99), np.ones((5, 5), np.uint8)) > 0
    if interior.sum() < 0.03 * edge**2:
        raise ValueError("Too little interior support to set the exposure gauge")

    reference = np.maximum(np.quantile(average[interior], 0.95, axis=0), 0.04)
    transmission = np.clip(average / reference, np.exp(-MAX_LOG_GAIN), 1)
    gain = -np.log(transmission).astype(np.float32)
    return paper, np.where(paper[..., None], gain, 0)


def relight_capture(photo, mask, edge, rng, *, clean=False, printing=None):
    paper, field = capture_light(photo, mask, edge)
    exposure = cv2.resize(
        photo.astype(np.float32) / 255, (edge, edge), interpolation=cv2.INTER_AREA
    )
    strength = rng.uniform(0.65, 1.38)
    if clean:
        field.fill(0)
    else:
        field = np.clip(strength * field, 0, MAX_LOG_GAIN)

    # Keep the captured lighting and surroundings in the photo's coordinates.
    # The print lies in a page-aligned box, not a metric reconstruction of
    # the sheet. Captured shadows are real; the ink and image formation are not.
    reflectance = exposure.copy()
    ys, xs = np.nonzero(paper)
    part = np.s_[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    h, w = paper[part].shape
    if printing is None:
        printing = _document(rng, edge, "printed" if clean else "mixed")

    layer = cv2.resize(printing, (w, h), interpolation=cv2.INTER_AREA)
    reflectance[part] = np.where(paper[part][..., None], layer, reflectance[part])
    darkened = linear_to_srgb(srgb_to_linear(reflectance) * np.exp(-field))
    darkened[~paper] = reflectance[~paper]
    return darkened, paper, field.astype(np.float32), reflectance


def capture_corpus(captures, edge, seed, device, *, documents, replays):
    rng = np.random.default_rng(seed)
    count = len(captures) * replays
    photos = np.empty((count, 3, edge, edge), dtype=np.uint8)
    targets = np.empty_like(photos)
    masks = np.empty((count, 1, edge, edge), dtype=np.uint8)
    fields = np.empty(photos.shape, dtype=np.float16)

    for index in range(count):
        photo, paper = captures[index % len(captures)]
        flip = rng.random() < 0.5
        turns = int(rng.integers(4))
        photo, paper = np.rot90(photo, turns), np.rot90(paper, turns)
        if flip:
            photo, paper = photo[:, ::-1], paper[:, ::-1]

        doc = None
        if rng.random() < 0.55:
            doc = documents[rng.integers(len(documents))]
            doc = np.rot90(doc, int(rng.integers(4)))

        observed, mask, field, target = relight_capture(
            photo, paper, edge, rng, clean=index % 5 == 0, printing=doc
        )
        photos[index] = np.uint8(np.rint(observed.transpose(2, 0, 1) * 255))
        targets[index] = np.uint8(np.rint(target.transpose(2, 0, 1) * 255))
        masks[index, 0] = mask
        fields[index] = field.transpose(2, 0, 1)

    return tuple(
        torch.from_numpy(array).to(device) for array in (photos, masks, fields, targets)
    )
