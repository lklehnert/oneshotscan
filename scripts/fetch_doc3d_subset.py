"""Fetch matched Doc3D ZIP members through the native Hugging Face SDK."""

import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import zipfile


REPOSITORY = "StonyBrook-CVLab/doc3D-dataset"
KINDS = {"img": ".png", "bm": ".mat", "wc": ".exr", "uv": ".exr"}


def index_members(archive, kind):
    """Index plain basenames without extracting untrusted archive paths."""
    members = {}

    for member in archive.infolist():
        path = PurePosixPath(member.filename)

        if member.is_dir():
            continue

        if (
            path.is_absolute()
            or ".." in path.parts
            or len(path.parts) != 3
            or path.parts[0] != kind
            or path.suffix != KINDS[kind]
            or member.file_size > 32 * 1024**2
            or member.flag_bits & 1
            or path.stem in members
        ):
            raise ValueError("Unexpected Doc3D archive member")

        members[path.stem] = member

    return members


def plan_members(indexes, count, seed, max_bytes, *, start_index=0):
    if (
        type(count) is not int
        or count < 1
        or type(start_index) is not int
        or start_index < 0
    ):
        raise ValueError("Subset count and offset must be nonnegative integers")

    common = set.intersection(*(set(index) for index in indexes.values()))
    identifiers = sorted(common)
    random.Random(seed).shuffle(identifiers)

    if start_index + count > len(identifiers):
        raise ValueError("Insufficient matched members for the requested subset")

    selected = []
    total = 0

    for identifier in identifiers[start_index : start_index + count]:
        size = sum(index[identifier].file_size for index in indexes.values())

        if total + size > max_bytes:
            raise ValueError("The requested subset exceeds its storage budget")

        total += size
        selected.append(identifier)

    if not selected:
        raise ValueError("No matched Doc3D archive members found")

    return selected, total


def fetch_subset(
    output,
    *,
    count=640,
    seed=827,
    max_bytes=3_500_000_000,
    start_index=0,
    revision=None,
):
    from huggingface_hub import HfApi, HfFileSystem

    output = Path(output)

    if output.exists() or output.is_symlink():
        raise FileExistsError("Doc3D acquisition needs a fresh directory")

    if type(count) is not int or not 1 <= count <= 2000 or max_bytes < 1:
        raise ValueError("Invalid bounded Doc3D subset request")

    revision = HfApi().dataset_info(REPOSITORY, revision=revision).sha
    filesystem = HfFileSystem()

    with ExitStack() as stack:
        archives = {}
        indexes = {}

        for kind in KINDS:
            remote = f"datasets/{REPOSITORY}@{revision}/doc3d/{kind}_1.zip"
            stream = stack.enter_context(
                filesystem.open(remote, "rb", block_size=256 * 1024)
            )
            archives[kind] = stack.enter_context(zipfile.ZipFile(stream))
            indexes[kind] = index_members(archives[kind], kind)

        selected, expected_bytes = plan_members(
            indexes, count, seed, max_bytes, start_index=start_index
        )
        output.mkdir(parents=True)
        samples = []
        receipt = {
            "repository": REPOSITORY,
            "revision": revision,
            "seed": seed,
            "start_index": start_index,
            "requested_samples": count,
            "selected_samples": len(selected),
            "uncompressed_byte_budget": max_bytes,
            "expected_uncompressed_bytes": expected_bytes,
            "transport": "seekable native HF SDK reads; selected ZIP members only",
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        (output / "acquisition.json").write_text(json.dumps(receipt, indent=2))

        for number, identifier in enumerate(selected):
            paths = {}
            hashes = {}

            for kind, suffix in KINDS.items():
                relative = Path(kind) / (identifier + suffix)
                destination = output / relative
                destination.parent.mkdir(exist_ok=True)
                temporary = destination.with_suffix(suffix + ".part")

                with archives[kind].open(indexes[kind][identifier]) as source:
                    with temporary.open("wb") as target:
                        shutil.copyfileobj(source, target, length=1024 * 1024)

                temporary.replace(destination)
                paths[kind] = str(relative)
                hashes[kind] = hashlib.sha256(destination.read_bytes()).hexdigest()

            # All acquired Doc3D examples remain training-only. This avoids
            # assuming that the rendering filename uniquely identifies a mesh.
            samples.append(
                {
                    "id": "hf1-" + identifier,
                    "mesh_id": "hf-shard1-training-only",
                    "split": "train",
                    "image": paths["img"],
                    "backward_map": paths["bm"],
                    "world_coordinates": paths["wc"],
                    "uv": paths["uv"],
                    "source_sha256": hashes,
                }
            )

            if (number + 1) % 40 == 0:
                print(json.dumps({"fetched_samples": number + 1}), flush=True)

        index = {
            "schema": "oneshotscan-authorized-doc3d-index-v1",
            "source_dataset": "doc3d",
            "bm_convention": "one-center",
            "bm_reference_hw": [448, 448],
            "bm_uv_domain": "one-step-to-one",
            "acquisition": receipt,
            "samples": samples,
        }
        (output / "index.json").write_text(json.dumps(index, indent=2))

    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--count", type=int, default=640)
    parser.add_argument("--seed", type=int, default=827)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--revision")
    parser.add_argument("--max-bytes", type=int, default=3_500_000_000)
    arguments = parser.parse_args()
    print(json.dumps(fetch_subset(**vars(arguments)), indent=2))


if __name__ == "__main__":
    main()
