"""Export the same three native document cases for each architecture."""

import argparse
import json
from pathlib import Path

from oneshotscan.evaluation.architecture_gallery import export_architecture_gallery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--specification", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    arguments = parser.parse_args()
    specification = json.loads(arguments.specification.read_text())
    receipt = export_architecture_gallery(specification, arguments.output)
    completed = [row for row in receipt["architectures"] if row["state"] == "completed"]
    print(
        json.dumps(
            {
                "cases": len(receipt["cases"]),
                "completed_architectures": len(completed),
                "pending_architectures": len(receipt["architectures"]) - len(completed),
                "image_bytes": receipt["image_bytes"],
                "image_resizing_applied": receipt["image_resizing_applied"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
