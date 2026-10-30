"""Training-only controls for image-conditioned source-address programs."""

import argparse
import hashlib
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
import torch

from oneshotscan.data.io import write_json
from oneshotscan.data.rgb_data import RGBPages
from oneshotscan.evaluation.address_program_audit import canonical_target
from oneshotscan.evaluation.photo_geometry import (
    distribution,
    sample_grid,
    unit_lattice,
)
from oneshotscan.geometry.address_program import AddressProgramCodec
from oneshotscan.geometry.grid import GridSpec
from oneshotscan.geometry.interpolation import BilinearGridMap
from oneshotscan.geometry.program_model import AddressProgramModel, program_loss


MANIFEST_HASH = "358b232406a60e994ae7599886152eb9a54a2e46d822d716e25223d3bdace294"
TRAINING_DATASETS = ("doc3d", "uvdoc-raw")


def select_control_indices(entries, *, seed):
    if any(entry["split"] != "train" for entry in entries):
        raise ValueError("Capacity controls accept training captures only")

    if any(entry["source_dataset"] not in TRAINING_DATASETS for entry in entries):
        raise ValueError("Capacity controls accept Doc3D and raw UVDoc only")

    if len({entry["id"] for entry in entries}) != len(entries):
        raise ValueError("Capacity controls require unique capture IDs")

    generator = np.random.default_rng(seed)
    selected = []

    for dataset in TRAINING_DATASETS:
        indices = [
            index
            for index, entry in enumerate(entries)
            if entry["source_dataset"] == dataset
        ]

        if len(indices) < 4:
            raise ValueError("The control requires four training captures per dataset")

        chosen = generator.choice(indices, size=4, replace=False)
        selected.extend(sorted(chosen.tolist()))

    return selected


def file_sha256(path):
    digest = hashlib.sha256()

    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def source_hashes():
    package = Path(__file__).resolve().parents[1]
    return {
        str(path.relative_to(package)): file_sha256(path)
        for path in sorted(package.rglob("*.py"))
    }


def prepare_data(manifest, output, *, seed=2519, material_hw=(17, 13)):
    manifest, output = Path(manifest), Path(output)

    if output.exists():
        raise FileExistsError("Fixed program data requires a fresh output directory")

    if file_sha256(manifest) != MANIFEST_HASH:
        raise ValueError("The control requires the fixed expanded provenance manifest")

    pages = RGBPages(manifest, "train", seed=seed)

    if len(pages) != 2111:
        raise ValueError("The expanded training corpus must retain all 2,111 captures")

    selected = select_control_indices(pages.entries, seed=seed)
    codec = AddressProgramCodec(tuple(material_hw))
    photos, masks, model_inputs, programs, references = [], [], [], [], []
    payload = {}

    for case, index in enumerate(selected):
        image, mask, xy = pages.composition(index, isotropic_augmentation=True)
        xyz = pages.samples[index]["xyz"]
        reference, ratio = canonical_target(xy, xyz)
        sampled = sample_grid(reference, unit_lattice(codec.material_hw))
        programs.append(codec.encode(sampled, ratio, tuple(pages.input_hw)))
        model_input = cv2.resize(image, (256, 256), interpolation=cv2.INTER_AREA)
        model_inputs.append(model_input.transpose(2, 0, 1))
        photos.append(image)
        masks.append(mask)
        references.append(sample_grid(reference, unit_lattice((177, 121))))
        payload[f"xy_{case}"] = xy
        payload[f"xyz_{case}"] = xyz

    payload.update(
        input_rgb_chw=np.ascontiguousarray(np.stack(model_inputs), dtype=np.float32),
        photos=np.stack(photos),
        masks=np.stack(masks),
        target_tokens=np.stack(programs),
        target_xy_dense=np.stack(references),
    )
    output.mkdir()
    data_path = output / "data.npz"
    np.savez_compressed(data_path, **payload)
    metadata = {
        "schema": "oneshotscan-program-fixed-training-data-v1",
        "role": "eight fixed TRAINING captures; no native development qualification",
        "manifest_sha256": MANIFEST_HASH,
        "data_sha256": file_sha256(data_path),
        "seed": seed,
        "input_hw": [256, 256],
        "prepared_scoring_hw": list(pages.input_hw),
        "codec": codec.configuration,
        "selected_entries": [pages.entries[index] for index in selected],
        "full_training_manifest_captures": len(pages),
        "preparation_source_sha256": source_hashes(),
        "preparation_peak_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        * 1024,
    }
    write_json(output / "metadata.json", metadata)
    print("FIXED_DATA", output, flush=True)
    print("DATA_SHA256", metadata["data_sha256"], flush=True)
    return metadata


def load_control_data(manifest, data):
    manifest, data = Path(manifest), Path(data)
    metadata = json.loads((data / "metadata.json").read_text())

    if metadata["schema"] != "oneshotscan-program-fixed-training-data-v1":
        raise ValueError("The fixed training-data schema is unsupported")

    if (
        metadata["manifest_sha256"] != MANIFEST_HASH
        or file_sha256(manifest) != MANIFEST_HASH
    ):
        raise ValueError("The training manifest changed")

    if file_sha256(data / "data.npz") != metadata["data_sha256"]:
        raise ValueError("The fixed training arrays changed")

    entries = metadata["selected_entries"]

    if len(entries) != 8 or any(entry["split"] != "train" for entry in entries):
        raise ValueError("A capacity control accepts exactly eight training captures")

    counts = {
        dataset: sum(entry["source_dataset"] == dataset for entry in entries)
        for dataset in TRAINING_DATASETS
    }

    if (
        counts != {"doc3d": 4, "uvdoc-raw": 4}
        or len({entry["id"] for entry in entries}) != 8
    ):
        raise ValueError("The fixed training mix or unique capture IDs changed")

    with np.load(data / "data.npz", allow_pickle=False) as arrays:
        payload = {name: arrays[name].copy() for name in arrays.files}

    codec = AddressProgramCodec(tuple(metadata["codec"]["material_hw"]))

    if payload["target_tokens"].shape != (8, codec.sequence_length):
        raise ValueError("The fixed training programs have incompatible dimensions")

    for tokens in payload["target_tokens"]:
        codec.decode(tokens, tuple(metadata["prepared_scoring_hw"]))

    return metadata, payload, codec


def score_programs(programs, arrays, codec, source_hw):
    lattice = unit_lattice((177, 121))
    spec = GridSpec(*codec.material_hw)
    errors, records = [], []
    diagonal = float(np.hypot(*source_hw))

    for tokens, target in zip(programs, arrays["target_xy_dense"], strict=True):
        try:
            decoded = codec.decode(tokens, source_hw)
            mapping = BilinearGridMap.prepare(spec, decoded.xy.reshape(-1, 2))
            sampled = mapping.sample(lattice[..., 1], lattice[..., 0])
            measured = np.linalg.norm(sampled.xy - target, axis=-1)
            measured = np.where(sampled.valid, measured, diagonal)
            record = {
                "status": "ok",
                "supported_fraction": float(sampled.valid.mean()),
                "mapping_error_prepared_px": distribution(measured.ravel()),
            }
        except ValueError as error:
            measured = np.full((177, 121), diagonal)
            record = {"status": "rejected", "reason": str(error)}

        errors.append(measured.ravel())
        records.append(record)

    return {
        "mapping_error_prepared_px": distribution(np.concatenate(errors)),
        "per_capture": records,
    }


def state_fingerprint(model):
    digest = hashlib.sha256()

    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())

    return digest.hexdigest()


def train_control(
    manifest,
    data,
    output,
    *,
    steps=2500,
    device="cuda",
    seed=2519,
    ordinal_weight=0.0,
    resume=False,
):
    output = Path(output)

    if type(steps) is not int or steps < 1 or not 0 <= ordinal_weight <= 10:
        raise ValueError("Training needs positive steps and an ordinal weight in 0..10")

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        raise ValueError("This control requires an approved CUDA device")

    if type(resume) is not bool or (output.exists() and not resume):
        raise FileExistsError("Inspect an existing trial before explicitly resuming")

    metadata, arrays, codec = load_control_data(manifest, data)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    model = AddressProgramModel(codec.material_hw)
    initial_state = state_fingerprint(model)
    configuration = {
        "schema": "oneshotscan-address-program-training-v1",
        "role": metadata["role"],
        "manifest_sha256": MANIFEST_HASH,
        "data_sha256": metadata["data_sha256"],
        "selected_entries": metadata["selected_entries"],
        "seed": seed,
        "steps": steps,
        "batch_size": 4,
        "ordinal_weight": ordinal_weight,
        "model_configuration": model.configuration,
        "initial_state_sha256": initial_state,
        "source_sha256": source_hashes(),
        "uses_old_checkpoint": False,
        "uses_pretrained_weights": False,
        "decoding_metric": "complete greedy autoregression from START without target prefix",
        "training_precision": "float32",
    }
    identity = hashlib.sha256(
        json.dumps(configuration, sort_keys=True).encode()
    ).hexdigest()
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    generator = np.random.default_rng(seed)
    history = []
    first_step = 1

    if resume:
        checkpoint = torch.load(
            output / "last.pt", map_location="cpu", weights_only=True
        )

        if (
            checkpoint["identity"] != identity
            or checkpoint["configuration"] != configuration
        ):
            raise ValueError(
                "The checkpoint's source, data or training configuration changed"
            )

        if checkpoint["step"] >= steps:
            raise ValueError(
                "Training is complete; inspect summary/evaluation artifacts"
            )

        model.load_state_dict(checkpoint["weights"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        generator.bit_generator.state = checkpoint["numpy_rng"]
        torch.set_rng_state(checkpoint["torch_rng"])
        torch.cuda.set_rng_state_all(checkpoint["cuda_rng"])
        history = checkpoint["history"]
        first_step = checkpoint["step"] + 1
    else:
        output.mkdir()
        write_json(output / "configuration.json", configuration)

    image = torch.from_numpy(arrays["input_rgb_chw"]).to(device)
    target = torch.from_numpy(arrays["target_tokens"]).to(device)
    byte_mask = torch.from_numpy(codec.forced_tokens()[1:] < 0).to(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()

    for step in range(first_step, steps + 1):
        model.train()
        batch = generator.integers(0, 8, size=4)
        optimizer.zero_grad(set_to_none=True)
        logits = model(image[batch], target[batch, :-1])
        loss, terms = program_loss(
            logits, target[batch, 1:], byte_mask, ordinal_weight=ordinal_weight
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        learning_rate = 2e-5 + 0.5 * (1e-3 - 2e-5) * (1 + np.cos(np.pi * step / steps))

        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        if step % 250 == 0 or step == steps:
            record = {
                "step": step,
                "loss": float(loss.detach()),
                **{name: float(value) for name, value in terms.items()},
            }
            history.append(record)
            checkpoint = {
                "schema": configuration["schema"],
                "step": step,
                "identity": identity,
                "configuration": configuration,
                "model_configuration": model.configuration,
                "codec_configuration": codec.configuration,
                "weights": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "numpy_rng": generator.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all(),
                "history": history,
            }
            temporary = output / "last.pt.tmp"
            torch.save(checkpoint, temporary)
            temporary.replace(output / "last.pt")
            write_json(output / "history.json", history)
            print(json.dumps(record), flush=True)

    model.eval()

    with torch.no_grad():
        teacher_logits = model(image, target[:, :-1])
        teacher_loss, _ = program_loss(teacher_logits, target[:, 1:], byte_mask)
        teacher_accuracy = float(
            (
                teacher_logits[:, byte_mask, :256].argmax(-1)
                == target[:, 1:][:, byte_mask]
            )
            .float()
            .mean()
        )
        shuffled_logits = model(image.roll(1, dims=0), target[:, :-1])
        shuffled_loss, _ = program_loss(shuffled_logits, target[:, 1:], byte_mask)

    del teacher_logits, shuffled_logits
    decode_started = time.monotonic()
    predicted = model.generate(image).cpu().numpy()
    torch.cuda.synchronize(device)
    decode_seconds = time.monotonic() - decode_started
    source_hw = tuple(metadata["prepared_scoring_hw"])
    predicted_score = score_programs(predicted, arrays, codec, source_hw)
    target_score = score_programs(arrays["target_tokens"], arrays, codec, source_hw)
    np.savez_compressed(
        output / "decoded-programs.npz",
        predicted=predicted,
        target=arrays["target_tokens"],
    )
    summary = {
        "role": metadata["role"],
        "qualifies_rgb_only_scanner": False,
        "captures": 8,
        "identity": identity,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "checkpoint_sha256": file_sha256(output / "last.pt"),
        "initial_state_sha256": initial_state,
        "teacher_forced_cross_entropy": float(teacher_loss),
        "teacher_forced_byte_accuracy": teacher_accuracy,
        "shuffled_rgb_teacher_forced_cross_entropy": float(shuffled_loss),
        "complete_greedy_training_programs": predicted_score,
        "annotation_program_representation_floor": target_score,
        "resources": {
            "device": torch.cuda.get_device_name(device),
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_process_ram_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            * 1024,
            "current_segment_wall_seconds": time.monotonic() - started,
            "eight_capture_batched_greedy_decode_seconds": decode_seconds,
        },
    }
    write_json(output / "summary.json", summary)
    print("SUMMARY", output / "summary.json")
    print("TRAINING_ONLY", json.dumps(predicted_score["mapping_error_prepared_px"]))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--manifest", type=Path, required=True)
    prepare.add_argument("--output", type=Path, required=True)
    prepare.add_argument("--seed", type=int, default=2519)
    train = commands.add_parser("train")
    train.add_argument("--manifest", type=Path, required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--steps", type=int, default=2500)
    train.add_argument("--device", default="cuda")
    train.add_argument("--seed", type=int, default=2519)
    train.add_argument("--ordinal-weight", type=float, default=0.0)
    train.add_argument("--resume", action="store_true")
    arguments = vars(parser.parse_args())
    operation = arguments.pop("operation")

    if operation == "prepare":
        prepare_data(**arguments)
    else:
        train_control(**arguments)


if __name__ == "__main__":
    main()
