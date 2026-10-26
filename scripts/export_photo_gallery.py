"""Copy native photo, ROI, query and scan views from verified evaluations."""

import argparse
import json
from pathlib import Path

from oneshotscan.evaluation.gallery import export_gallery


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--ids", required=True, nargs="+")
    arguments = vars(parser.parse_args())
    arguments["report_path"] = arguments.pop("report")
    arguments["identifiers"] = arguments.pop("ids")
    report = export_gallery(**arguments)
    print(
        json.dumps(
            {
                "examples": len(report["rows"]),
                "rejected": sum(row["status"] == "rejected" for row in report["rows"]),
                "resized": report["image_resizing_applied"],
            }
        )
    )


if __name__ == "__main__":
    main()
