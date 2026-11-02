"""Fail closed on predominantly black Doc3D training backgrounds."""

from collections import Counter
import math

from oneshotscan.data.rgb_data import load_rgb_manifest


MAX_BLACK_BACKGROUND_FRACTION = 0.5
ALLOWED_SOURCES = {"doc3d", "uvdoc-raw"}


def audit_training_backgrounds(payload, identifiers=None):
    """Report eligible training IDs without changing the manifest or its splits."""
    entries = payload["samples"]
    indexed = {entry["id"]: entry for entry in entries}

    if len(indexed) != len(entries):
        raise ValueError("Training background policy requires unique capture IDs")

    if identifiers is None:
        selected = [entry for entry in entries if entry["split"] == "train"]
    else:
        if (
            not isinstance(identifiers, (tuple, list))
            or not identifiers
            or any(not isinstance(identifier, str) for identifier in identifiers)
            or len(set(identifiers)) != len(identifiers)
            or any(identifier not in indexed for identifier in identifiers)
        ):
            raise ValueError("The selected training capture IDs are malformed")

        selected = [indexed[identifier] for identifier in identifiers]

    if not selected or any(
        entry["split"] != "train" or entry["source_dataset"] not in ALLOWED_SOURCES
        for entry in selected
    ):
        raise ValueError("Select only Doc3D and UVDoc training captures")

    eligible, blocked, records = [], [], []

    for entry in selected:
        record = {"id": entry["id"], "source_dataset": entry["source_dataset"]}
        fraction = None

        if entry["source_dataset"] == "doc3d":
            fraction = entry.get("black_background_fraction")
            valid = (
                type(fraction) in (int, float)
                and math.isfinite(fraction)
                and 0 <= fraction <= 1
            )

            if not valid:
                record["reason"] = "missing or malformed black-background metadata"
            elif fraction >= MAX_BLACK_BACKGROUND_FRACTION:
                record["reason"] = "at least half of the recorded background is black"

            record["black_background_fraction"] = fraction if valid else None

        if "reason" in record:
            blocked.append(record)
        else:
            eligible.append(entry["id"])

        records.append(record)

    eligible_sources = Counter(
        indexed[identifier]["source_dataset"] for identifier in eligible
    )
    return {
        "schema": "oneshotscan-training-background-policy-v1",
        "maximum_black_background_fraction_exclusive": MAX_BLACK_BACKGROUND_FRACTION,
        "selected_capture_ids": [entry["id"] for entry in selected],
        "eligible_capture_ids": eligible,
        "eligible_counts_by_source": dict(eligible_sources),
        "blocked_captures": blocked,
        "captures": records,
        "compliant": not blocked,
        "manifest_mutated": False,
        "split_assignments_changed": False,
    }


def load_training_background_audit(manifest, identifiers=None):
    # Keep all existing capture, geometry and texture-family leakage checks.
    payload = load_rgb_manifest(manifest)
    return audit_training_backgrounds(payload, identifiers)


def require_training_backgrounds(manifest, identifiers):
    audit = load_training_background_audit(manifest, identifiers)

    if not audit["compliant"]:
        blocked = ", ".join(entry["id"] for entry in audit["blocked_captures"])
        raise ValueError("Training background policy rejects: " + blocked)

    return audit
