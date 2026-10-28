"""Exact per-capture recovery for interrupted geometry evaluations."""

import hashlib
import json
from pathlib import Path

import numpy as np

from oneshotscan.data.io import write_json
from oneshotscan.evaluation.photo_geometry import GRID_HW, METRIC_HW


ERROR_LENGTHS = {
    "grid_source": int(np.prod(GRID_HW)),
    "grid_normalized": int(np.prod(GRID_HW)),
    "dense_source": int(np.prod(METRIC_HW)),
    "dense_normalized": int(np.prod(METRIC_HW)),
}
SCHEMA = "oneshotscan-geometry-capture-recovery-v1"


def array_fingerprint(array):
    array = np.ascontiguousarray(array)
    header = json.dumps([array.dtype.str, list(array.shape)]).encode()
    digest = hashlib.sha256(header)
    digest.update(array.tobytes())
    return digest.hexdigest()


def validate_errors(errors):
    if set(errors) != set(ERROR_LENGTHS):
        raise ValueError("Recovery requires every original geometry error array")

    for name, length in ERROR_LENGTHS.items():
        values = np.asarray(errors[name])

        if (
            values.shape != (length,)
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
            or (values < 0).any()
        ):
            raise ValueError("Recovery errors must retain finite fixed-lattice values")


class GeometryEvaluationJournal:
    """Commit complete observations atomically, preserving raw error values.

    A resumed evaluation must use the same protocol and input arrays. Quantiles
    are recomputed from the original per-point errors, including all penalties.
    A temporary file left before atomic replacement is never a completed capture.
    """

    def __init__(self, output, protocol, *, resume=False):
        self.output = Path(output)
        encoded_protocol = json.dumps(protocol, sort_keys=True, allow_nan=False)
        self.protocol_sha256 = hashlib.sha256(encoded_protocol.encode()).hexdigest()
        self.captures = self.output / "capture-errors"

        if type(resume) is not bool:
            raise ValueError("Evaluation resume must be an explicit boolean")

        if self.output.is_symlink():
            raise ValueError("Evaluation output cannot be a symlink")

        if resume:
            protocol_path = self.output / "protocol.json"

            if not protocol_path.is_file() or not self.captures.is_dir():
                raise ValueError(
                    "Resume requires an evaluation with exact error caches"
                )

            if (self.output / "report.json").exists():
                raise FileExistsError("This evaluation already has a complete report")

            if json.loads(protocol_path.read_text()) != protocol:
                raise ValueError("Evaluation protocol changed; use a fresh output")
        else:
            if self.output.exists():
                raise FileExistsError("Geometry evaluation requires a fresh output")

            self.captures.mkdir(parents=True)
            write_json(self.output / "protocol.json", protocol)

    def _path(self, position):
        if type(position) is not int or position < 0:
            raise ValueError("Recovery position must be a nonnegative integer")

        return self.captures / f"{position:05d}.npz"

    def load(self, position, identity):
        path = self._path(position)

        if not path.exists():
            return None

        with np.load(path, allow_pickle=False) as payload:
            if set(payload.files) != set(ERROR_LENGTHS) | {"envelope"}:
                raise ValueError("Invalid geometry recovery fields")

            envelope = json.loads(str(payload["envelope"].item()))
            errors = {name: payload[name].copy() for name in ERROR_LENGTHS}

        if (
            envelope.get("schema") != SCHEMA
            or envelope.get("protocol_sha256") != self.protocol_sha256
            or envelope.get("identity") != identity
            or envelope.get("record", {}).get("id") != identity.get("id")
        ):
            raise ValueError("Recovery capture identity or protocol changed")

        validate_errors(errors)
        return envelope["record"], errors

    def save(self, position, identity, record, errors):
        path = self._path(position)

        if path.exists():
            raise FileExistsError("A completed recovery capture cannot be overwritten")

        if record.get("id") != identity.get("id"):
            raise ValueError("Recovery record does not match its capture identity")

        validate_errors(errors)
        envelope = {
            "schema": SCHEMA,
            "protocol_sha256": self.protocol_sha256,
            "identity": identity,
            "record": record,
        }
        encoded = json.dumps(envelope, sort_keys=True, allow_nan=False)
        temporary = path.with_suffix(".npz.tmp")

        with temporary.open("wb") as stream:
            np.savez_compressed(stream, envelope=np.array(encoded), **errors)

        temporary.replace(path)


def capture_identity(identifier, image, annotation_xy, xyz, composition):
    return {
        "id": identifier,
        "image_sha256": array_fingerprint(image),
        "annotation_xy_sha256": array_fingerprint(annotation_xy),
        "annotation_xyz_sha256": array_fingerprint(xyz),
        "composition": composition,
    }
