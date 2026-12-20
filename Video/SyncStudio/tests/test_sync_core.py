"""Run with: python -m unittest discover -s tests -v"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from sync_core import Anchor, build_mapping, make_uniform_times, mapping_rows, read_bf_log


class LogTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def log(self, body: str, encoding: str = "utf-8-sig"):
        path = self.root / "log.csv"
        path.write_bytes(body.encode(encoding))
        return read_bf_log(path)

    def test_utf8_contiguous_and_diagnostics(self):
        log = self.log("frame,timestamp,Δt[s]\n1,60103.0,0.01\n2,60103.01,0.01\n3,60103.03,0.02\n")
        self.assertEqual(log.encoding, "utf-8-sig")
        self.assertEqual(log.diagnostics["rows"], 3)
        self.assertEqual(log.diagnostics["frame_last"], 3)
        np.testing.assert_allclose(log.bind(3), [0, .01, .03], atol=1e-11)

    def test_cp932(self):
        log = self.log("frame,timestamp,速度\n0,1,2\n1,1.01,2\n", "cp932")
        self.assertEqual(log.encoding, "cp932")
        np.testing.assert_allclose(log.bind(2), [0, .01])

    def test_count_mismatch_requires_explicit(self):
        log = self.log("frame,timestamp\n1,10\n2,10.1\n3,10.2\n4,10.3\n")
        with self.assertRaisesRegex(ValueError, "Automatic binding is unsafe"):
            log.bind(3)
        np.testing.assert_allclose(log.bind(3, first_log_frame_id=2), [0, .1, .2])
        np.testing.assert_allclose(log.relative_times, [0, .1, .2, .3])
        with self.assertRaisesRegex(ValueError, "missing"):
            log.bind(4, first_log_frame_id=2)

    def test_missing_ids_not_bound_by_row_order(self):
        log = self.log("frame,timestamp\n1,10\n2,10.1\n4,10.3\n5,10.4\n")
        self.assertEqual(log.diagnostics["missing_frame_id_count"], 1)
        with self.assertRaisesRegex(ValueError, "contiguous"):
            log.bind(4)
        with self.assertRaisesRegex(ValueError, "missing"):
            log.bind(3, 1)
        np.testing.assert_allclose(log.bind(2, 4), [0, .1])

    def test_bad_schema_and_empty(self):
        for body in ("", "frame,x\n1,0\n", "frame,timestamp\n", "frame,timestamp\n1,\n"):
            with self.subTest(body=body), self.assertRaises(ValueError):
                self.log(body)

    def test_bad_frame_ids(self):
        for values in ("1,0\n1,1", "2,0\n1,1", "1.5,0\n2,1", "-1,0\n0,1", "NaN,0\n1,1"):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.log("frame,timestamp\n" + values + "\n")

    def test_nonmonotone_and_nonfinite_timestamps(self):
        for values in ("1,0\n2,0", "1,2\n2,1", "1,NaN\n2,2", "1,0\n2,inf", "1,86399\n2,0"):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.log("frame,timestamp\n" + values + "\n")

    def test_nonzero_start_requires_confirmation(self):
        log = self.log("frame,timestamp\n100,0\n101,.02\n")
        with self.assertRaises(ValueError):
            log.bind(2)
        np.testing.assert_allclose(log.bind(2, 100), [0, .02])


class MappingTests(unittest.TestCase):
    def test_uniform_fallback_explicit_and_validated(self):
        np.testing.assert_allclose(make_uniform_times(4, 100), [0, .01, .02, .03])
        for fps in (0, -1, np.nan, np.inf):
            with self.subTest(fps=fps), self.assertRaises(ValueError):
                make_uniform_times(4, fps)
        for count in (0, 2.5, True):
            with self.subTest(count=count), self.assertRaises(ValueError):
                make_uniform_times(count, 100)

    def test_irregular_bf_nearest_and_tie_earlier(self):
        bf = np.array([0, .1, .17, .3, .49, .5])
        result = build_mapping(6, bf, [Anchor(0, 0), Anchor(5, 5)])
        np.testing.assert_allclose(result.target_bf_time, [0, .1, .2, .3, .4, .5])
        np.testing.assert_array_equal(result.bf_index, [0, 1, 2, 3, 4, 5])
        np.testing.assert_allclose(result.time_error_seconds, [0, 0, -.03, 0, .09, 0], atol=1e-12)
        tied = build_mapping(3, np.array([.1, .3]), [Anchor(0, 0), Anchor(2, 1)])
        np.testing.assert_array_equal(tied.bf_index, [0, 0, 1])

    def test_piecewise_exact_anchor_and_no_extrapolation(self):
        bf = np.arange(20, dtype=float) * .1
        anchors = [Anchor(2, 1), Anchor(4, 8), Anchor(7, 15)]
        result = build_mapping(10, bf, anchors)
        np.testing.assert_array_equal(result.bf_index[[2, 4, 7]], [1, 8, 15])
        np.testing.assert_array_equal(result.valid, [False, False, True, True, True, True, True, True, False, False])
        self.assertTrue(np.isnan(result.target_bf_time[[0, 1, 8, 9]]).all())
        np.testing.assert_array_equal(result.bf_index[[0, 1, 8, 9]], [-1, -1, -1, -1])
        np.testing.assert_array_equal(result.residual_seconds, [0, 0, 0])

    def test_acquisition_times_not_playback_rate(self):
        bf = np.arange(11) * .1
        ft = np.array([100.0, 100.1, 100.9, 101.0])
        result = build_mapping(4, bf, [Anchor(0, 0), Anchor(3, 10)], fluo_times=ft)
        np.testing.assert_allclose(result.target_bf_time, [0, .1, .9, 1], atol=1e-12)
        np.testing.assert_array_equal(result.bf_index, [0, 1, 9, 10])
        self.assertEqual(result.diagnostics["independent_axis"], "fluorescence_acquisition_seconds")

    def test_anchors_reject_duplicates_reverse_noninteger_range(self):
        bf = np.arange(20) * .01
        cases = [
            [], [Anchor(0, 0)], [Anchor(0, 0), Anchor(0, 10)],
            [Anchor(5, 10), Anchor(2, 15)], [Anchor(0, 10), Anchor(5, 2)],
            [Anchor(0, 2), Anchor(5, 2)], [Anchor(-1, 0), Anchor(5, 10)],
            [Anchor(0, 0), Anchor(6, 10)], [Anchor(0, 0), Anchor(5, 20)],
            [Anchor(0, 0), Anchor(5, 10.1)], [Anchor(0, 0), Anchor(True, 10)],
        ]
        for anchors in cases:
            with self.subTest(anchors=anchors), self.assertRaises(ValueError):
                build_mapping(6, bf, anchors)

    def test_input_time_validation(self):
        anchors = [Anchor(0, 0), Anchor(2, 2)]
        for bf in ([0, 0, 1], [0, np.nan, 1], [1, .5, 2], [[0, 1, 2]]):
            with self.subTest(bf=bf), self.assertRaises(ValueError):
                build_mapping(3, bf, anchors)
        with self.assertRaises(ValueError):
            build_mapping(3, [0, 1, 2], anchors, fluo_times=[0, 1])
        with self.assertRaises(ValueError):
            build_mapping(3, [0, 1, 2], anchors, mode="guess")

    def test_affine_fit_residual_and_real_out_of_range_not_clipped(self):
        bf = np.arange(11, dtype=float)
        anchors = [Anchor(0, 0), Anchor(1, 1), Anchor(10, 10)]
        perfect = build_mapping(11, bf, anchors, mode="affine")
        self.assertTrue(perfect.valid.all())
        np.testing.assert_allclose(perfect.residual_seconds, [0, 0, 0], atol=1e-12)
        uneven = [Anchor(0, 0), Anchor(5, 1), Anchor(10, 10)]
        result = build_mapping(11, bf, uneven, mode="affine")
        self.assertFalse(result.valid[0])
        self.assertEqual(result.bf_index[0], -1)
        self.assertTrue(np.isnan(result.target_bf_time[0]))
        np.testing.assert_allclose(result.residual_seconds, [-4 / 3, 8 / 3, -4 / 3])
        self.assertGreater(result.diagnostics["anchor_rms_residual_seconds"], 0)

    def test_affine_float_boundary_roundoff_does_not_lose_endpoints(self):
        bf = np.linspace(0, 0.7, 71)
        result = build_mapping(8, bf, [Anchor(0, 0), Anchor(3, 30), Anchor(7, 70)], mode="affine")
        self.assertTrue(result.valid.all())
        self.assertEqual(result.bf_index[0], 0)
        self.assertEqual(result.bf_index[-1], 70)

    def test_mapping_rows_roundtrip_audit(self):
        bf = np.array([0, .1, .23, .5, .9])
        ft = np.array([10, 11, 12, 13, 14])
        result = build_mapping(5, bf, [Anchor(1, 1), Anchor(3, 3)], fluo_times=ft)
        rows = mapping_rows(result, bf, ft)
        self.assertEqual(rows[0]["bf_index0"], -1)
        self.assertIsNone(rows[0]["bf_frame1"])
        self.assertIsNone(rows[0]["target_bf_relative_s"])
        self.assertEqual(rows[1]["fluo_frame1"], 2)
        self.assertEqual(rows[1]["bf_frame1"], 2)
        self.assertEqual(rows[1]["fluo_acquisition_relative_s"], 1)
        # A provenance JSON must be valid strict JSON, not non-standard NaN.
        decoded = json.loads(json.dumps(rows, allow_nan=False))
        self.assertEqual(decoded, rows)
        output = io.StringIO(newline="")
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
        recovered = list(csv.DictReader(io.StringIO(output.getvalue())))
        self.assertEqual(recovered[0]["bf_frame1"], "")
        for row in recovered:
            if row["valid"] == "True":
                j = int(row["bf_index0"])
                self.assertEqual(int(row["bf_frame1"]), j + 1)
                self.assertAlmostEqual(float(row["selected_bf_relative_s"]), bf[j])
                self.assertAlmostEqual(
                    float(row["selection_error_s"]),
                    bf[j] - float(row["target_bf_relative_s"]),
                )


if __name__ == "__main__":
    unittest.main()
