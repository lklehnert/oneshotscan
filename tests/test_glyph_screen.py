import numpy as np

from oneshotscan.evaluation.glyph_screen import perturbations, summarize
from oneshotscan.evaluation.photo_geometry import unit_lattice


def test_perturbations_preserve_all_four_page_boundaries():
    for field in perturbations(unit_lattice((31, 23))).values():
        assert np.linalg.norm(field, axis=-1).max() == 1
        assert np.count_nonzero(field[[0, -1]]) == 0
        assert np.count_nonzero(field[:, [0, -1]]) == 0


def test_unsupported_comparisons_stay_in_denominator():
    report = summarize(
        [
            {
                "comparisons": [
                    {
                        "amplitude_source_px": 2.0,
                        "status": "ok",
                        "correct_map_preferred": True,
                        "score_delta": 0.1,
                    },
                    {"amplitude_source_px": 2.0, "status": "unsupported"},
                ]
            },
            {"status": "no_glyphs", "comparisons": []},
        ]
    )["2.0"]
    assert report["correct_preferred_supported_fraction"] == 1
    assert report["correct_preferred_all_fraction"] == 0.5
    assert report["comparisons"] == 2
