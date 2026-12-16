"""Regression tests for the generated photograph and its training labels."""

import unittest

import cv2 as cv
import numpy as np

import synthetic_documents as documents


class SyntheticDocumentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cv.setNumThreads(1)

    def test_seed_reproducibility_and_split_isolation(self):
        config = {**documents.DEFAULTS, "long_edge": [320, 320]}
        a = documents.render(31, "train", 0, config)
        repeat = documents.render(31, "train", 0, config)
        test = documents.render(31, "test", 0, config)
        self.assertEqual(a.metadata, repeat.metadata)
        self.assertEqual(a.folds, repeat.folds)
        for key in ("photo", "reference", "paper", "backward"):
            self.assertTrue(np.array_equal(getattr(a, key), getattr(repeat, key)), key)
        self.assertNotEqual(a.metadata["id"], test.metadata["id"])
        self.assertFalse(np.array_equal(a.reference, test.reference))

    def test_labels_align_across_fold_families(self):
        for index, family in enumerate((*documents.FOLDS, documents.RIGID_ACCORDION,
                                        documents.OBLIQUE_ACCORDION)):
            with self.subTest(family=family):
                config = {**documents.DEFAULTS, "long_edge": [420, 420], "folds": [family],
                          "cameras": ["wide"], "fold_strength": [.92, 1]}
                doc = documents.render(52, "test", index, config, grid_shape=(45, 31))
                h, w = doc.paper.shape
                self.assertEqual(doc.photo.shape, (h, w, 3))
                self.assertEqual(max(h, w), 420)
                self.assertEqual(doc.backward.shape, (45, 31, 2))
                self.assertGreater(doc.paper.sum(), .1 * h * w)
                self.assertLess(doc.paper.sum(), .9 * h * w)
                count, _, stats, _ = cv.connectedComponentsWithStats(doc.paper)
                self.assertGreaterEqual(count, 2)
                self.assertGreater(stats[1:, cv.CC_STAT_AREA].max(), .999 * doc.paper.sum())
                grid = doc.backward
                right = np.diff(grid, axis=1)[:-1]
                down = np.diff(grid, axis=0)[:, :-1]
                self.assertTrue((right[..., 0] * down[..., 1] - right[..., 1] * down[..., 0] > 0).all())
                interior = np.rint(grid[2:-2, 2:-2]).astype(int)
                self.assertTrue(doc.paper[interior[..., 1], interior[..., 0]].all())
                self.assertEqual(bool(doc.folds), family not in ("flat", "round"))
                tolerant_mask = cv.dilate(doc.paper, np.ones((5, 5), np.uint8))
                for fold, (a, b, offset, _) in zip(doc.folds, doc.metadata["hinges"]):
                    u, v = np.asarray(fold["uv"]).T
                    self.assertGreater(len(u), 2)
                    np.testing.assert_allclose(a * (u - .5) + b * (v - .5), offset, atol=1e-6)
                    for i in (0, -1):
                        self.assertLess(min(u[i], 1 - u[i], v[i], 1 - v[i]), 1e-6)
                    x, y = np.rint(fold["xy"]).astype(int).T
                    self.assertTrue(tolerant_mask[y, x].all())

    def test_rigid_accordion_preserves_panel_lengths(self):
        surface = documents.Surface(
            0.7, [(0., 1., -.26, 1.21), (0., 1., .18, -1.42)],
            0., 0., 0., np.eye(3), 2., 0., rigid_accordion=True,
        )
        material_rows = np.array([0., .24, .68, 1.])
        y, z, dy, dz = surface.accordion_profile(material_rows, 1.)
        np.testing.assert_allclose(np.hypot(np.diff(y), np.diff(z)), np.diff(material_rows),
                                   atol=1e-12)
        np.testing.assert_allclose(np.hypot(dy, dz), 1., atol=1e-12)
        self.assertGreater(np.ptp(z), .1)

    def test_oblique_accordion_preserves_the_local_paper_metric(self):
        surface = documents.Surface(
            1.4, [(.8, .6, -.19, 1.1), (.8, .6, .22, -1.2)],
            0., 0., 0., documents.rotation(.12, -.18, .2), 2., -.13, rigid_accordion=True,
        )
        u, v = np.meshgrid(np.linspace(.05, .95, 10), np.linspace(.08, .92, 12))
        _, along, across, _ = surface.oblique_profile(u, v, 1.)
        np.testing.assert_allclose(np.sum(np.square(along), axis=0), surface.aspect**2, atol=1e-12)
        np.testing.assert_allclose(np.sum(np.square(across), axis=0), 1., atol=1e-12)
        np.testing.assert_allclose(np.sum(np.asarray(along) * across, axis=0), 0., atol=1e-12)

        x, y, jacobian = surface.project(u, v, derivatives=True)
        step = 1e-6
        xu, yu = surface.project(u + step, v)
        xv, yv = surface.project(u, v + step)
        numeric = tuple(delta / step for delta in (xu - x, xv - x, yu - y, yv - y))
        np.testing.assert_allclose(jacobian, numeric, atol=1e-6)

    def test_paired_accordion_angles_keep_the_same_camera_and_print(self):
        config = {**documents.DEFAULTS, "long_edge": [360, 360]}
        horizontal, oblique = (
            documents.render(312, "test", 4, {**config, "folds": [family]})
            for family in (documents.RIGID_ACCORDION, documents.OBLIQUE_ACCORDION)
        )
        for field in ("photo_hw", "camera_angles_rad", "radial_distortion", "exposure"):
            self.assertEqual(horizontal.metadata[field], oblique.metadata[field])
        np.testing.assert_array_equal(horizontal.reference, oblique.reference)
        self.assertEqual(len(horizontal.folds), len(oblique.folds))
        self.assertTrue(all(abs(a) > .05 and abs(b) > .05 for a, b, _, _ in oblique.metadata["hinges"]))

    def test_forward_map_inverts_photo_points_on_the_paper(self):
        config = {**documents.DEFAULTS, "long_edge": [340, 340], "folds": [documents.RIGID_ACCORDION]}
        doc = documents.render(17, "test", 0, config, with_forward=True)
        inside = doc.paper.astype(bool)
        np.testing.assert_array_equal(np.isfinite(doc.forward).all(axis=2), inside)
        y, x = np.where(inside)
        uv = doc.forward[y[::23], x[::23]]
        h, w = doc.backward.shape[:2]
        mapped = cv.remap(doc.backward, (uv[:, 0] * (w - 1))[:, None], (uv[:, 1] * (h - 1))[:, None],
                          cv.INTER_LINEAR)[:, 0]
        expected = np.column_stack((x[::23], y[::23]))
        residual = np.linalg.norm(mapped - expected, axis=1)
        self.assertLess(float(np.percentile(residual, 99)), .5)

    def test_strong_folds_converge_with_wide_angle_projection(self):
        config = {**documents.DEFAULTS, "folds": ["accordion", "cross", "mixed"],
                  "fold_strength": [.92, 1], "cameras": ["wide"], "long_edge": [264, 340]}
        for seed, index in ((11, 15), (15, 29)):
            with self.subTest(seed=seed, index=index):
                doc = documents.render(seed, "test", index, config)
                grid = np.rint(doc.backward[3:-3, 3:-3]).astype(int)
                self.assertTrue(doc.paper[grid[..., 1], grid[..., 0]].all())

    def test_intersecting_folds_do_not_project_ink_into_the_background(self):
        config = {**documents.DEFAULTS, "folds": ["mixed"], "long_edge": [460, 1030]}
        doc = documents.render(945715, "train", 965, config)
        self.assertFalse(doc.paper[506, 48])
        self.assertFalse(doc.paper[522, 66:70].any())
        grid = np.rint(doc.backward[3:-3, 3:-3]).astype(int)
        self.assertTrue(doc.paper[grid[..., 1], grid[..., 0]].all())

    def test_short_background_flyer_renders_without_room_for_a_figure(self):
        flyer = documents.print_page(np.random.default_rng(42), 5.5, "flyer", 440)
        self.assertEqual(flyer.shape, (80, 440, 3))
        self.assertGreater(int(flyer.max()) - int(flyer.min()), 50)


if __name__ == "__main__":
    unittest.main()
