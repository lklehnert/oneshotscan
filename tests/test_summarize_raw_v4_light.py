import json

from scripts.summarize_raw_v4_light import compact


def test_summary_keeps_repeat_photos_separate_by_lighting_profile(tmp_path):
    path = tmp_path / "report.json"
    rows = [
        {
            "case": "photo",
            "profile": profile,
            "scores": {"raw": {"rgb_mae": 0.1}, "candidate": {"rgb_mae": error}},
        }
        for profile, error in [("step", 0.05), ("crease", 0.25)]
    ]
    path.write_text(json.dumps({"weights": {}, "per_case": rows}))

    report = compact(path, ("raw", "candidate"), "raw")

    assert report["n"] == 2
    assert "scores" not in report
    assert report["profiles"]["step"]["candidate"]["rgb_mae_above_baseline"] == 0
    crease = report["profiles"]["crease"]["candidate"]
    assert crease["rgb_mae"]["p95"] == 0.25
    assert crease["largest_regressions"] == [("photo", 0.15)]
