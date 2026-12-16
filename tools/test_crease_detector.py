"""Regression tests for tracing a crease at an angle in the page map."""

from pathlib import Path
import runpy
import unittest

import numpy as np


trace_direction = runpy.run_path(str(Path(__file__).with_name("crease-detector.py")))["trace_direction"]


class CreaseTracingTest(unittest.TestCase):
    def setUp(self):
        y, x = np.indices((193, 193), dtype=np.float32)
        self.field = np.stack((x, y), axis=-1)
        self.columns = np.arange(193)
        self.crease = np.rint(48 + 0.32 * self.columns).astype(int)

    def test_traces_supported_inclined_line(self):
        heat = np.zeros((193, 193), np.float32)
        for offset in (-1, 0, 1):
            heat[self.crease + offset, self.columns] = 1
        lines = list(trace_direction(heat, self.field, .85))
        self.assertEqual(len(lines), 1)
        start, end = lines[0][0], lines[0][-1]
        self.assertAlmostEqual(start[1], self.crease[0], delta=3)
        self.assertAlmostEqual(end[1], self.crease[-1], delta=3)

    def test_rejects_ridge_without_end_to_end_evidence(self):
        heat = np.zeros((193, 193), np.float32)
        heat[self.crease[40:145], self.columns[40:145]] = 1
        self.assertEqual(list(trace_direction(heat, self.field, .85)), [])

    def test_keeps_both_endpoints_on_a_shallow_ridge(self):
        heat = np.zeros((193, 193), np.float32)
        shallow = np.rint(75 + .085 * (self.columns - 96)).astype(int)
        heat[shallow, self.columns] = 1
        lines = list(trace_direction(heat, self.field, .85))
        self.assertEqual(len(lines), 1)
        self.assertAlmostEqual(lines[0][0][1], shallow[0], delta=3)
        self.assertAlmostEqual(lines[0][-1][1], shallow[-1], delta=3)

    def test_requires_support_at_the_paper_edges(self):
        heat = np.zeros((193, 193), np.float32)
        heat[self.crease, self.columns] = 1
        y = np.arange(193)[:, None]
        lighting_step = np.float32(0.55 + 0.25 * (y > self.crease))
        printed_rule = np.full_like(heat, 0.8)
        printed_rule[self.crease[36:-36], self.columns[36:-36]] = 0.25
        self.assertEqual(len(list(trace_direction(heat, self.field, .85, lighting_step))), 1)
        self.assertEqual(list(trace_direction(heat, self.field, .85, printed_rule)), [])


if __name__ == "__main__":
    unittest.main()
