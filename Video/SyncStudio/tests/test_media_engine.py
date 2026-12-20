from __future__ import annotations
import csv
import json
from pathlib import Path
import tempfile
import unittest
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from media_engine import (VideoReader, ViewSettings, crop_xy, registration_matrix,
                          render_views, export_bundle, ExportCancelled, MediaError)


def create_video(path: Path, count: int = 12, size=(80, 60), codec="FFV1"):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), 80, size)
    if not writer.isOpened():
        raise RuntimeError("Test codec unavailable")
    arrays = []
    for index in range(count):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        frame[:] = (index * 9, 10 + index * 7, 30 + index * 3)
        cv2.rectangle(frame, (index + 10, 15), (index + 18, 23), (250, 100, 35), -1)
        writer.write(frame)
        arrays.append(frame)
    writer.release()
    return arrays


def mapping():
    return [{"fluo_index0": i, "fluo_frame1": i + 1,
             "bf_index0": i * 2 if 1 <= i <= 4 else -1,
             "bf_frame1": i * 2 + 1 if 1 <= i <= 4 else "",
             "target_bf_relative_s": i * 2 / 80 if 1 <= i <= 4 else "",
             "selected_bf_relative_s": i * 2 / 80 if 1 <= i <= 4 else "",
             "selection_error_s": 0.0 if 1 <= i <= 4 else "",
             "valid": 1 <= i <= 4} for i in range(6)]


class TestMediaEngine(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bf_path = self.root / "brightfield.avi"
        self.fluo_path = self.root / "fluorescence.avi"
        self.bf = create_video(self.bf_path)
        self.fluo = create_video(self.fluo_path, count=6, size=(120, 100))

    def tearDown(self):
        self.temp.cleanup()

    def test_random_and_sequential_decode_and_boundaries(self):
        with VideoReader(self.bf_path, cache_mb=0.02) as reader:
            self.assertEqual(reader.info["frame_count"], 12)
            for idx in (0, 3, 2, 11, 5, 6, 7, 0):
                np.testing.assert_array_equal(reader.read(idx), self.bf[idx])
            with self.assertRaises(IndexError):
                reader.read(-1)
            with self.assertRaises(IndexError):
                reader.read(12)
            with self.assertRaises(TypeError):
                reader.read(1.0)
            self.assertLessEqual(reader._cache_bytes, reader._cache_limit)
        with self.assertRaises(MediaError):
            reader.read(0)

    def test_crop_strict(self):
        cropped = crop_xy(self.fluo[0], (5, 10, 79, 59))
        self.assertEqual(cropped.shape, (59, 79, 3))
        np.testing.assert_array_equal(cropped, self.fluo[0][10:69, 5:84])
        for rect in ((-1, 0, 10, 10), (0, 0, 121, 100), (0, 0, 0, 10), (0.1, 0, 10, 10)):
            with self.assertRaises(ValueError):
                crop_xy(self.fluo[0], rect)

    def test_long_forward_seek_and_reported_position_failure(self):
        path = self.root / "long.avi"
        frames = create_video(path, count=20)
        with VideoReader(path, cache_mb=0) as reader:
            np.testing.assert_array_equal(reader.read(0), frames[0])
            np.testing.assert_array_equal(reader.read(19), frames[19])
            np.testing.assert_array_equal(reader.read(4), frames[4])
            with self.assertRaises(MediaError):
                reader._check_position(9)

    def test_identity_flip_translation_and_color(self):
        bf = self.bf[0]
        fluo = bf.copy()
        s = ViewSettings()
        np.testing.assert_allclose(registration_matrix(bf.shape, fluo.shape, s), [[1, 0, 0], [0, 1, 0]])
        views = render_views(bf, fluo, s)
        np.testing.assert_array_equal(views["bf"], bf)
        np.testing.assert_array_equal(views["overlay"], bf)
        s.flip_x = True
        np.testing.assert_array_equal(render_views(bf, fluo, s)["bf"], bf[:, ::-1])
        s.flip_x = False
        s.dx = 3
        shifted = render_views(bf, fluo, s)["bf"]
        np.testing.assert_array_equal(shifted[:, 3:], bf[:, :-3])
        self.assertTrue(np.all(shifted[:, :3] == 0))
        s.dx = 0
        s.alpha = 1
        s.fluo_gain = 2
        np.testing.assert_array_equal(render_views(bf, fluo, s)["overlay"], np.clip(fluo.astype(int) * 2, 0, 255).astype(np.uint8))

    def test_modes_and_no_mutation(self):
        original = self.bf[0].copy()
        for mode in ("blend", "edges", "checker"):
            s = ViewSettings(crop=(1, 2, 79, 59), overlay_mode=mode, bf_invert=True)
            views = render_views(self.bf[0], self.fluo[0], s)
            self.assertEqual(views["overlay"].shape, (59, 79, 3))
        np.testing.assert_array_equal(self.bf[0], original)

    def test_export_exact_frame_map_and_native_source(self):
        output = self.root / "export"
        progress = []
        result = export_bundle(self.bf_path, self.fluo_path, output, mapping(),
                               ViewSettings(crop=(5, 5, 79, 59), bf_gain=2),
                               playback_fps=10, codec="FFV1", progress=lambda d, t: progress.append((d, t)),
                               session={"example": "test"})
        self.assertTrue(result["complete"])
        self.assertEqual(result["frames"], 4)
        self.assertEqual(progress[-1], (4, 4))
        with VideoReader(output / "synchronized_brightfield.avi") as reader:
            for out_idx, src_idx in enumerate((2, 4, 6, 8)):
                np.testing.assert_array_equal(reader.read(out_idx), self.bf[src_idx])
            self.assertEqual(reader.info["frame_count"], 4)
        with VideoReader(output / "fluorescence_xy.avi") as reader:
            decoded = reader.read(0)
            self.assertEqual(decoded.shape, (60, 80, 3))
            np.testing.assert_array_equal(decoded[:59, :79], self.fluo[1][5:64, 5:84])
            self.assertTrue(np.all(decoded[-1] == 0))
            self.assertTrue(np.all(decoded[:, -1] == 0))
        with (output / "frame_map.csv").open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(rows[0]["output_frame1"], "")
        self.assertEqual(rows[1]["output_frame1"], "1")
        self.assertEqual(rows[4]["bf_frame1"], "9")
        self.assertEqual(rows[5]["export_status"], "outside_mapping")
        self.assertTrue(json.loads((output / "export_metadata.json").read_text())["complete"])
        self.assertFalse((output / "INCOMPLETE.txt").exists())

    def test_cancel_and_existing_folder(self):
        output = self.root / "cancelled"
        status = {"done": 0}
        with self.assertRaises(ExportCancelled):
            export_bundle(self.bf_path, self.fluo_path, output, mapping(), ViewSettings(),
                          codec="FFV1", cancelled=lambda: status["done"] >= 2,
                          progress=lambda d, t: status.update(done=d))
        self.assertTrue((output / "INCOMPLETE.txt").exists())
        meta = json.loads((output / "export_metadata.json").read_text())
        self.assertFalse(meta["complete"])
        self.assertEqual(meta["written_frames"], 2)
        with self.assertRaises(FileExistsError):
            export_bundle(self.bf_path, self.fluo_path, output, mapping(), ViewSettings())

    def test_csv_only_and_invalid_mappings(self):
        output = self.root / "csv"
        result = export_bundle(self.bf_path, self.fluo_path, output, mapping(), ViewSettings(), make_videos=False)
        self.assertEqual(result["frames"], 4)
        self.assertFalse(list(output.glob("*.avi")))
        bad = mapping()
        bad[2]["valid"] = False
        with self.assertRaises(ValueError):
            export_bundle(self.bf_path, self.fluo_path, self.root / "invalid", bad, ViewSettings())
        self.assertFalse((self.root / "invalid").exists())

    def test_mjpg_smoke(self):
        output = self.root / "mjpg"
        result = export_bundle(self.bf_path, self.fluo_path, output, mapping(), ViewSettings(), codec="MJPG")
        self.assertEqual(result["frames"], 4)
        with VideoReader(output / "overlay.avi") as reader:
            self.assertEqual(reader.read(3).shape, (100, 120, 3))


if __name__ == "__main__":
    unittest.main()
