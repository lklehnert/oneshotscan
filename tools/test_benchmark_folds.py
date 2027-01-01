"""Verify that the fold metric isolates local changes in the backward map."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import runpy
from tempfile import TemporaryDirectory
import unittest

import numpy as np


benchmark = runpy.run_path(str(Path(__file__).with_name("benchmark-folds.py")))
evaluate = benchmark["evaluate"]
fold_chart_error = benchmark["fold_chart_error"]


class FoldScoreTest(unittest.TestCase):
    def setUp(self):
        self.uv = np.meshgrid(np.linspace(0, 1, 201), np.linspace(0, 1, 201))
        u, v = self.uv
        self.flat = np.stack((600 * u, 800 * v), axis=-1)
        self.folded = self.flat.copy()
        self.folded[..., 0] += 80 * abs(u - .5)

    def test_translation_and_shear_leave_bend_unchanged(self):
        u, _ = self.uv
        shifted = self.folded + np.stack((u * 80 + 20, -u * 30 + 40), axis=-1)
        error = evaluate(shifted, self.folded, self.uv, [.5], [])
        self.assertAlmostEqual(error["fold_bend_rms_px"], 0.)
        self.assertGreater(error["near_fold_rms_px"], 50.)

    def test_detects_missing_derivative_change(self):
        error = evaluate(self.flat, self.folded, self.uv, [.5], [])
        self.assertAlmostEqual(error["fold_bend_rms_px"], 2.)

    def test_chart_row_error_distinguishes_tilt_and_bend(self):
        u, _ = self.uv
        score = benchmark["chart_row_error"]
        straight = score(self.flat + [8., 4.], self.flat, (800, 600))
        tilted = self.flat.copy()
        tilted[..., 1] += 30 * (u - .5)
        tilt = score(tilted, self.flat, (800, 600))
        curved = self.flat.copy()
        curved[..., 1] += 20 * np.sin(np.pi * u)
        bend = score(curved, self.flat, (800, 600))
        rotated = score(np.rot90(self.flat), self.flat, (800, 600))

        self.assertAlmostEqual(straight["chart_row_bend_rms_800"], 0.)
        self.assertAlmostEqual(straight["chart_row_tilt_rms_800"], 0.)
        self.assertAlmostEqual(tilt["chart_row_bend_rms_800"], 0.)
        self.assertGreater(tilt["chart_row_tilt_rms_800"], 6.)
        self.assertGreater(bend["chart_row_bend_rms_800"], 4.)
        self.assertAlmostEqual(bend["chart_row_tilt_rms_800"], 0.)
        self.assertEqual(bend["chart_inverse_coverage"], 1.)
        self.assertAlmostEqual(rotated["chart_row_bend_rms_800"], 0.)
        self.assertGreater(rotated["chart_row_tilt_rms_800"], 190.)

    def test_chart_spacing_detects_stretch_along_straight_rows(self):
        score = benchmark["chart_row_error"]
        scaled = score(self.flat * [1.05, 1.], self.flat, (800, 600))
        stretched = score(self.folded, self.flat, (800, 600))
        self.assertAlmostEqual(scaled["chart_row_spacing_rms_800"], 0.)
        self.assertAlmostEqual(stretched["chart_row_bend_rms_800"], 0.)
        self.assertAlmostEqual(stretched["chart_row_tilt_rms_800"], 0.)
        self.assertGreater(stretched["chart_row_spacing_rms_800"], 8.)

    def test_column_drift_detects_shear_hidden_by_straight_even_rows(self):
        score = benchmark["chart_row_error"]
        translated = score(self.flat + [8., 4.], self.flat, (800, 600))
        shifted = self.flat.copy()
        shifted[..., 0] += 24 * (self.uv[1] - .5)
        shear = score(shifted, self.flat, (800, 600))
        self.assertAlmostEqual(translated["chart_column_drift_rms_800"], 0.)
        self.assertAlmostEqual(shear["chart_row_spacing_rms_800"], 0.)
        self.assertAlmostEqual(shear["chart_row_bend_rms_800"], 0.)
        self.assertGreater(shear["chart_column_drift_rms_800"], 3.)

    def test_chart_row_error_omits_failed_inverse(self):
        score = benchmark["chart_row_error"](self.flat + 900, self.flat, (800, 600))
        self.assertEqual(score["chart_inverse_coverage"], 0.)
        self.assertIsNone(score["chart_row_bend_rms_800"])
        self.assertIsNone(score["chart_row_tilt_rms_800"])
        self.assertIsNone(score["chart_row_spacing_rms_800"])
        self.assertIsNone(score["chart_column_drift_rms_800"])

    def test_unfolded_pages_have_no_bend_score(self):
        error = evaluate(self.flat, self.flat, self.uv, [], [])
        self.assertIsNone(error["near_fold_rms_px"])
        self.assertIsNone(error["fold_bend_rms_px"])

    def test_fold_chart_error_measures_normal_placement(self):
        v = np.linspace(.1, .9, 21)
        crease = {"uv": np.column_stack((np.full_like(v, .5), v)),
                  "xy": np.column_stack((np.full_like(v, 300.), 800 * v))}
        score = fold_chart_error(self.flat + [30., 80.], [crease], [(1., 0., 0., .2)])
        self.assertAlmostEqual(score["normal_rms"], .05)
        self.assertEqual(score["matched"], score["attempted"])

    def test_fold_chart_error_reports_an_uncovered_crease(self):
        crease = {"uv": [[.5, .5]], "xy": [[900., 400.]]}
        score = fold_chart_error(self.flat, [crease], [(1., 0., 0., .2)])
        self.assertEqual(score, {"normal_rms": None, "matched": 0, "attempted": 1})

    def test_scanner_comparison_pairs_successful_results_only(self):
        rows = [
            {"case": "paired", "actual_folds": 1, "proposed_folds": 0,
             "sample": {"camera": "wide", "photo_hw": [730, 1240]},
             "status": {"baseline": "applied", "comparison": "applied"},
             "scores": {"baseline": {"rms_px": 9.0}, "comparison": {"rms_px": 5.0}}},
            {"case": "failed", "actual_folds": 1, "proposed_folds": 0,
             "status": {"baseline": "applied", "comparison": "scanner failed"},
             "scores": {"baseline": {"rms_px": 100.0}}},
            {"case": "recovered", "actual_folds": 1, "proposed_folds": 0,
             "sample": {"camera": "wide", "photo_hw": [730, 1240]},
             "status": {"baseline": "scanner failed", "comparison": "applied"},
             "scores": {"comparison": {"rms_px": 3.0}}},
        ]
        with TemporaryDirectory() as path, redirect_stdout(StringIO()):
            directory = Path(path)
            benchmark["write_report"](directory, rows, 0.85)
            summary = json.loads((directory / "summary.json").read_text())
            csv = (directory / "loss.csv").read_text()
        comparison = summary["comparison"]
        self.assertEqual(summary["baseline_failures"], 1)
        self.assertEqual(comparison["comparison_failures"], 1)
        self.assertEqual(comparison["aggregate"]["folded"]["rms_px"],
                         {"pages": 1, "baseline": 9.0, "comparison": 5.0, "delta": -4.0,
                          "delta_median": -4.0, "delta_p90": -4.0, "delta_max": -4.0})
        self.assertEqual(comparison["by_factor"]["camera"]["wide"]["scan_availability"],
                         {"both": 1, "baseline_only": 0, "comparison_only": 1, "neither": 0})
        self.assertEqual(comparison["by_factor"]["photo_long_edge_px"][">=1200"]["metrics"]
                         ["rms_px"]["pages"], 1)
        self.assertIn("failed,comparison,scanner failed", csv)
        self.assertIn("recovered,baseline,scanner failed", csv)

    def test_format_error_uses_render_dimensions_even_for_identical_grids(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            for tag, size in (("baseline", [800, 720]), ("comparison", [1200, 900])):
                (folder / tag).mkdir()
                np.save(folder / tag / "backward-map.npy", self.flat)
                (folder / tag / "pipeline.json").write_text(json.dumps({"output_hw": size}))
            scores = benchmark["measure_runs"](
                folder, {"baseline": "applied", "comparison": "applied"},
                self.flat, self.uv, [], [], reference_hw=(800, 600),
            )
        self.assertAlmostEqual(scores["baseline"]["aspect_log_error"], np.log(1.2))
        self.assertAlmostEqual(scores["comparison"]["aspect_log_error"], 0.)
        self.assertEqual(scores["baseline"]["rms_px"], scores["comparison"]["rms_px"])

    def test_format_comparison_checks_the_final_contour(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            for name in ("localized", "text", "boundary", "surface", "paragraph"):
                np.save(folder / f"stage-{name}.npy", self.flat)
            (folder / "pipeline.json").write_text(json.dumps({
                "projected_hw": [800, 720], "output_hw": [800, 600],
            }))
            rows = []
            for offset in (0, 100):
                np.save(folder / "backward-map.npy", self.flat + offset)
                stages = benchmark["measure_geometry_stages"](
                    folder, self.flat, self.uv, [], [], (), (900, 700), None, reference_hw=(800, 600))
                rows.append({"geometry_stages": stages})
        comparison = benchmark["summarize_geometry_stages"](rows)["final_to_render"]
        self.assertEqual(comparison["pages"], 1)
        self.assertAlmostEqual(comparison["metrics"]["aspect_log_error"]["delta"], -np.log(1.2))

    def test_candidate_can_be_scored_when_baseline_fails(self):
        with TemporaryDirectory() as path:
            folder = Path(path)
            (folder / "comparison").mkdir()
            np.save(folder / "comparison" / "backward-map.npy", self.flat)
            scores = benchmark["measure_runs"](
                folder, {"baseline": "failed", "comparison": "applied"},
                self.flat, self.uv, [], [],
            )
        self.assertEqual(set(scores), {"comparison"})
        self.assertAlmostEqual(scores["comparison"]["rms_px"], 0.)

    def test_stage_summary_requires_correct_input_contour_for_surface(self):
        names = ("localized", "text", "boundary", "surface", "paragraph")
        with TemporaryDirectory() as path:
            folder = Path(path)
            for name in names:
                np.save(folder / f"stage-{name}.npy",
                        self.flat + 100 if name == "boundary" else self.flat)
            np.save(folder / "backward-map.npy", self.flat)
            stages = benchmark["measure_geometry_stages"](
                folder, self.flat, self.uv, [], [], (), (900, 700), None)
        report = benchmark["summarize_geometry_stages"]([{"geometry_stages": stages}])
        self.assertFalse(stages["boundary"]["contour"]["accepted"])
        self.assertTrue(stages["surface"]["contour"]["accepted"])
        self.assertEqual(report["text_to_boundary"]["pages"], 1)
        self.assertEqual(report["boundary_to_surface"]["pages"], 0)
        self.assertEqual(report["surface_to_paragraph"]["pages"], 1)
        self.assertNotIn("surface_to_row-alignment", report)
        self.assertNotIn("paragraph_to_directions", report)

    def test_row_alignment_and_spacing_use_their_own_input_contours(self):
        names = ("localized", "text", "boundary", "surface", "paragraph")
        with TemporaryDirectory() as path:
            folder = Path(path)
            for name in names:
                np.save(folder / f"stage-{name}.npy", self.flat)
            np.save(folder / "backward-map.npy", self.flat)

            def measure():
                return benchmark["measure_geometry_stages"](
                    folder, self.flat, self.uv, [], [], (), (900, 700), None)

            older = measure()
            np.save(folder / "stage-row-alignment.npy", self.flat + 100)
            np.save(folder / "stage-plane.npy", self.flat + 100)
            np.save(folder / "stage-directions.npy", self.flat + 100)
            np.save(folder / "stage-baselines.npy", self.flat)
            staged = measure()
        report = benchmark["summarize_geometry_stages"](
            [{"geometry_stages": row} for row in (older, staged)])
        self.assertEqual(report["surface_to_paragraph"]["pages"], 2)
        self.assertEqual(report["surface_to_row-alignment"]["pages"], 1)
        self.assertEqual(report["row-alignment_to_paragraph"]["pages"], 0)
        self.assertEqual(report["paragraph_to_plane"]["pages"], 1)
        self.assertEqual(report["plane_to_directions"]["pages"], 0)
        self.assertEqual(report["paragraph_to_directions"]["pages"], 1)
        self.assertEqual(report["directions_to_baselines"]["pages"], 0)
        self.assertEqual(report["baselines_to_final"]["pages"], 1)
        self.assertEqual(report["directions_to_final"]["pages"], 0)
        self.assertEqual(report["paragraph_to_final"]["pages"], 2)

    def test_fold_input_requires_a_correct_contour_and_identical_grid(self):
        baseline = self.flat + 30
        different = baseline.copy()
        different[100, 100, 1] += 1
        with TemporaryDirectory() as path:
            folder = Path(path)
            for tag in ("baseline", "detected", "oracle"):
                (folder / tag).mkdir()
            np.save(folder / "baseline" / "backward-map.npy", baseline)
            np.save(folder / "detected" / "before-supplied-folds.npy", baseline)
            np.save(folder / "oracle" / "before-supplied-folds.npy", different)
            status = dict(detected="applied", oracle="applied", reviewed_reference="applied")
            review = benchmark["fold_input_review"](folder, status, baseline, (900, 700), None)
            self.assertEqual(review["variants"], {
                "detected": "qualified",
                "oracle": "fold input differs from baseline",
                "reviewed_reference": "fold input unavailable",
            })
            review = benchmark["fold_input_review"](
                folder, status, baseline + [35, 0], (900, 700), None)
            self.assertEqual(set(review["variants"].values()), {"baseline contour failed"})

    def test_controlled_report_counts_only_qualified_fold_pairs(self):
        rows = []
        for case, outcome, candidate in (
            ("paired", "qualified", 4.),
            ("different_grid", "fold input differs from baseline", 1.),
            ("bad_contour", "baseline contour failed", 20.),
        ):
            rows.append(dict(case=case, actual_folds=1, proposed_folds=1,
                             status=dict(baseline="applied", detected="applied"),
                             scores=dict(baseline=dict(near_fold_rms_px=10.),
                                         detected=dict(near_fold_rms_px=candidate)),
                             fold_input=dict(variants=dict(detected=outcome))))
        with TemporaryDirectory() as path, redirect_stdout(StringIO()):
            directory = Path(path)
            benchmark["write_report"](directory, rows, .85)
            summary = json.loads((directory / "summary.json").read_text())
        self.assertEqual(summary["aggregate"]["folded"]["detected"]["near_fold_rms_px"], 25 / 3)
        detected = summary["contour_qualified_fold_variants"]["variants"]["detected"]
        self.assertEqual(detected["folded"]["near_fold_rms_px"]["pages"], 1)
        self.assertEqual(detected["folded"]["near_fold_rms_px"]["delta"], -6.)
        self.assertEqual(detected["coverage"], {
            "qualified": 1,
            "fold input differs from baseline": 1,
            "baseline contour failed": 1,
        })

    def test_contour_correspondence_detects_motion_along_the_same_edge(self):
        u, _ = self.uv
        reference = self.flat + 30
        shifted = reference.copy()
        shifted[..., 0] += 40 * np.sin(np.pi * u)
        quality = benchmark["contour_quality"](shifted, reference, (900, 700))
        self.assertTrue(quality["accepted"])
        self.assertEqual(quality["iou"], 1.)
        self.assertGreater(quality["edge_correspondence_rms_px"][0], 20.)
        self.assertAlmostEqual(quality["edge_correspondence_rms_px"][1], 0.)
        np.testing.assert_allclose(quality["edge_shape_rms_px"], 0., atol=1e-8)
        np.testing.assert_allclose(quality["edge_along_rms_px"],
                                   quality["edge_correspondence_rms_px"], atol=1e-8)
        np.testing.assert_allclose(quality["corner_error_px"], 0., atol=1e-8)

    def test_contour_shape_distinguishes_normal_displacement(self):
        reference = self.flat + 30
        quality = benchmark["contour_quality"](reference + [0., 4.], reference, (900, 700))
        np.testing.assert_allclose(np.take(quality["edge_shape_rms_px"], [0, 2]), 4.)
        np.testing.assert_allclose(np.take(quality["edge_along_rms_px"], [0, 2]), 0., atol=1e-8)
        np.testing.assert_allclose(quality["corner_error_px"], 4.)


if __name__ == "__main__":
    unittest.main()
