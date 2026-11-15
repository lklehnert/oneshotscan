"""Package the completed runs, including failures, without rerunning inference.

Run from the repository root after the commands in docs/raw-scanner.md, using
the artifact paths below. Refuses existing destinations; never overwrites them.
"""

import hashlib
from pathlib import Path
import shutil

import numpy as np
from PIL import Image

from oneshotscan.data.io import read_rgb, write_json
from oneshotscan.pipeline.raw_scan import render_raw, source_digest


def main():
    data = Path("docs/data/raw-scanner-v1")
    examples = Path("docs/examples/raw-scanner-v1")
    if data.exists() or examples.exists():
        raise FileExistsError("Evidence destination already exists")
    data.mkdir(parents=True)
    examples.mkdir(parents=True)
    old = Path("docs/examples/content-cyclic-native-v1")
    gallery = Path("artifacts/raw-gallery-final")
    shutil.copytree(gallery, data / "gallery")
    shutil.copy2(
        "data/raw-scan-benchmark/receipt.json", data / "benchmark-receipt.json"
    )
    shutil.copy2(
        "data/raw-native-references/receipt.json", data / "native-receipt.json"
    )
    shutil.copy2("artifacts/raw-final-tests.log", data / "tests.log")
    lines = [
        "# Raw scanner: fixed examples and failure cases\n",
        "[Method, protocol and limitations](../../raw-scanner.md). All images are "
        "lossless PNG; click through for original resolution. No whitening or "
        "learned/generated texture. Input is always first.\n",
        "## Three existing development compositions\n",
        "**Not untouched phone photos or an independent holdout.** Both new "
        "framing variants are retained; full-frame analysis fails badly with "
        "this much background. Auto framing is experimental, not the default. "
        "The deep fold is worse than old C4 in the matched geometry score. "
        "[All scores and transforms](../../data/raw-scanner-v1/gallery/report.json).\n",
    ]
    replay_records = []

    def replay(directory, source):
        photo = read_rgb(source)
        import json

        diagnostic = json.loads((directory / "diagnostics.json").read_text())
        assert source_digest(photo) == diagnostic["source_sha256"]
        with np.load(directory / "backward-map.npz", allow_pickle=False) as saved:
            alignment = str(saved["grid_alignment"]) if "grid_alignment" in saved else "endpoints"
            image, mask = render_raw(photo, saved["xy"], tuple(saved["output_hw"]), alignment=alignment)
        png = np.asarray(Image.open(directory / "scan.png").convert("RGB"))
        valid = np.asarray(Image.open(directory / "valid.png")) > 0
        assert np.array_equal(np.rint(image * 255).astype(np.uint8), png)
        assert np.array_equal(mask, valid)
        replay_records.append(
            {
                "directory": str(directory),
                "source": str(source),
                "decoded_source_hash_exact": True,
                "png_replay_exact": True,
                "valid_replay_exact": True,
            }
        )

    for identifier in ("08_00010_1", "08_00018_1", "10_00041_1"):
        lines += [
            f"### {identifier}\n",
            "| Original input | Old C4 raw scan | New experimental auto crop | New full frame (failure) |",
            "|---|---|---|---|",
            f"| ![Input](../content-cyclic-native-v1/{identifier}-input.png) "
            f"| ![Old C4](../content-cyclic-native-v1/cyclic-{identifier}-scan.png) "
            f"| ![New auto](../../data/raw-scanner-v1/gallery/{identifier}-auto/scan.png) "
            f"| ![New none](../../data/raw-scanner-v1/gallery/{identifier}-none/scan.png) |\n",
            f"[Auto grid/mask/receipt](../../data/raw-scanner-v1/gallery/{identifier}-auto/) · "
            f"[Full-frame grid/mask/receipt](../../data/raw-scanner-v1/gallery/{identifier}-none/)\n",
        ]
        for crop in ("none", "auto"):
            replay(
                data / "gallery" / f"{identifier}-{crop}",
                old / f"{identifier}-input.png",
            )

    lines += [
        "## Four fixed benchmark indices (chosen before scoring)\n",
        "These use measured real paper geometry with composited texture/background. "
        "Full-frame is the default and the favorable aggregate benchmark result; "
        "the auto-crop ablation has catastrophic tail failures. "
        "[Full 50 results](../../data/raw-scanner-v1/fullframe/report.json) · "
        "[Auto 50 results](../../data/raw-scanner-v1/auto/report.json). "
        "No reference orientation is applied to the images shown.\n",
    ]
    for variant, artifact in (
        ("fullframe", "raw-scan-fullframe-final"),
        ("auto", "raw-scan-auto-final"),
    ):
        root = Path("artifacts") / artifact
        target = data / variant
        target.mkdir()
        for path in root.iterdir():
            if path.is_file():
                shutil.copy2(path, target / path.name)
        for identifier in ("00001", "00016", "00023", "00041"):
            destination = examples / variant / identifier
            shutil.copytree(root / identifier, destination)
            replay(destination, destination / "input.png")
    for identifier in ("00001", "00016", "00023", "00041"):
        lines += [
            f"### {identifier}\n",
            "| Input | Same predicted corners only | New full-frame nonlinear | Experimental auto crop |",
            "|---|---|---|---|",
            f"| ![Input](fullframe/{identifier}/input.png) "
            f"| ![Homography](fullframe/{identifier}/same-corners.png) "
            f"| ![Raw full](fullframe/{identifier}/scan.png) "
            f"| ![Raw auto](auto/{identifier}/scan.png) |\n",
        ]
    (examples / "gallery.md").write_text("\n".join(lines))
    write_json(data / "replay.json", {"weights_free_replays": replay_records})
    manifest = []
    for root in (data, examples):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                manifest.append(
                    {
                        "path": str(path),
                        "bytes": path.stat().st_size,
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    }
                )
    write_json(data / "manifest.json", {"files": manifest})
    print(
        f"Packaged {len(manifest)} files, {len(replay_records)} exact PNG/mask/source replays"
    )


if __name__ == "__main__":
    main()
