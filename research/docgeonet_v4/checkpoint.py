"""Hash-pinned, statically inspected, weights-only strict checkpoint loading."""

import hashlib
from pathlib import Path
import pickletools
import zipfile

import torch


LEGACY_GLOBALS = {
    "collections OrderedDict",
    "torch FloatStorage",
    "torch LongStorage",
    "torch._utils _rebuild_tensor_v2",
}
DYNAMIC_OPCODES = {
    "STACK_GLOBAL",
    "EXT1",
    "EXT2",
    "EXT4",
    "INST",
    "OBJ",
    "NEWOBJ",
    "NEWOBJ_EX",
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def inspect_checkpoint(path):
    """Inspect metadata only; pickletools parses opcodes, never executes them.

    Torch's built-in unsafe-global scanner only accepts modern ZIP saves.
    The original public weights use five legacy pickle streams followed by
    raw storages. Reject dynamic globals and any nonstandard tensor global.
    The subsequent weights_only loader remains the security boundary.
    """
    if zipfile.is_zipfile(path):
        unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path)
        if unsafe:
            raise ValueError(f"Unsafe checkpoint globals: {unsafe}")

        return {"format": "torch-zip", "unsafe_globals": unsafe}

    globals_seen, ends = set(), []
    with Path(path).open("rb") as stream:
        for _ in range(5):
            for opcode, argument, _ in pickletools.genops(stream):
                if stream.tell() > 2 * 1024 * 1024:
                    raise ValueError("Legacy checkpoint metadata exceeds bounded scan")

                if opcode.name in DYNAMIC_OPCODES:
                    raise ValueError(f"Unsupported dynamic opcode: {opcode.name}")

                if opcode.name == "GLOBAL":
                    globals_seen.add(argument)

            ends.append(stream.tell())

    if globals_seen - LEGACY_GLOBALS:
        raise ValueError(
            f"Unsafe legacy globals: {sorted(globals_seen - LEGACY_GLOBALS)}"
        )

    return {
        "format": "torch-legacy-five-streams",
        "globals": sorted(globals_seen),
        "metadata_stream_ends": ends,
    }


def load_strict(model, path, expected_sha256, prefix):
    if sha256(path) != expected_sha256:
        raise ValueError("Checkpoint content hash does not match official LFS offer")

    inspection = inspect_checkpoint(path)
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a complete tensor state dictionary")

    if not all(isinstance(key, str) and key.startswith(prefix) for key in state):
        raise ValueError("Unexpected or mixed checkpoint key prefixes")

    if not all(isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError("Checkpoint contains non-tensor values")

    if not all(torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint contains nonfinite tensors")

    stripped = {key[len(prefix) :]: value for key, value in state.items()}
    model.load_state_dict(stripped, strict=True)

    return {
        "checkpoint": str(path),
        "checkpoint_sha256": expected_sha256,
        "strict_state_tensors": len(state),
        "elements": sum(value.numel() for value in state.values()),
        "inspection": inspection,
    }
