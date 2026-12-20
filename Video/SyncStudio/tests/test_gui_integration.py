"""End-to-end offscreen GUI checks using a generated synthetic demo."""
import csv
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox
from studio import Studio, blocked_set
from media_engine import VideoReader
from create_demo import generate

ROOT = Path(__file__).resolve().parents[1]


class GuiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.demo_directory = tempfile.TemporaryDirectory()
        cls.demo_root = Path(cls.demo_directory.name)
        generate(cls.demo_root)

    @classmethod
    def tearDownClass(cls):
        cls.demo_directory.cleanup()

    def setUp(self):
        self.w = Studio()
        self.w.show()
        self.dialog_patch = patch.multiple(
            QMessageBox,
            information=lambda *args: QMessageBox.StandardButton.Ok,
            warning=lambda *args: QMessageBox.StandardButton.Ok,
            question=lambda *args: QMessageBox.StandardButton.Yes,
        )
        self.dialog_patch.start()
        self.w.open_session(path=str(self.demo_root / "demo_project.json"))
        self.wait(lambda: self.w.preview_is_current())

    def wait(self, predicate, seconds=12):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.app.processEvents()
            if predicate():
                return
            time.sleep(.005)
        self.fail("GUI operation timed out: " + self.w.top_status.text())

    def tearDown(self):
        if self.w.export_worker and self.w.export_worker.isRunning():
            self.w.export_worker.cancel.set()
            self.w.export_worker.wait(5000)
        self.w.dirty = False
        self.w.close()
        self.dialog_patch.stop()

    def test_demo_real_load_seek_and_session_roundtrip(self):
        self.assertEqual(self.w.bf_info["frame_count"], 480)
        self.assertEqual(self.w.fluo_info["frame_count"], 50)
        np.testing.assert_array_equal(self.w.mapping.bf_index, 80 + 6 * np.arange(50))
        self.assertEqual(self.w.crop, (0, 0, 480, 320))
        for ff in [25, 50, 2, 40]:
            self.w.change_fluo(ff)
            self.wait(lambda: self.w.preview_is_current())
            self.assertEqual(self.w.frames["bf_index"], 80 + 6 * (ff - 1))
            self.assertEqual(self.w.frames["fluo_index"], ff - 1)
        with tempfile.TemporaryDirectory() as folder:
            project = str(Path(folder) / "saved_project.json")
            with patch("studio.QFileDialog.getSaveFileName", return_value=(project, "")):
                self.assertTrue(self.w.save_session())
            session = json.loads(Path(project).read_text(encoding="utf-8"))
            self.assertEqual(session["ui"]["fluo_frame1"], 40)
            self.assertFalse(session["timing"]["fluo_clock_pending"])
            self.w.open_session(path=project)
            self.wait(lambda: self.w.preview_is_current())
            self.assertEqual(self.w.fluo_spin.value(), 40)
            np.testing.assert_array_equal(self.w.mapping.bf_index, 80 + 6 * np.arange(50))

    def test_export_from_gui_records_log_ids_and_all_four_movies(self):
        blocked_set(self.w.log_verified, True)
        blocked_set(self.w.crop_verified, True)
        self.w.sync_verified.setChecked(True)
        self.assertTrue(self.w.sync_verified.isChecked())
        self.w.codec.setCurrentIndex(self.w.codec.findData("FFV1"))
        with tempfile.TemporaryDirectory() as folder:
            with patch("studio.QFileDialog.getExistingDirectory", return_value=folder):
                self.w.begin_export(True)
            self.wait(lambda: self.w.export_worker is not None and not self.w.export_worker.isRunning(), seconds=20)
            self.app.processEvents()
            output = next(Path(folder).glob("sync_export_*"))
            self.assertFalse((output / "INCOMPLETE.txt").exists())
            with (output / "frame_map.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 50)
            for i, r in enumerate(rows):
                self.assertEqual(int(r["bf_frame1"]), 81 + 6 * i)
                self.assertEqual(int(r["bf_log_frame_id"]), 81 + 6 * i)
                self.assertEqual(int(r["output_frame1"]), i + 1)
            for name in ["synchronized_brightfield.avi", "fluorescence_xy.avi", "overlay.avi", "side_by_side.avi"]:
                with VideoReader(output / name) as video:
                    self.assertEqual(video.info["frame_count"], 50)
                    self.assertIsNotNone(video.read(49))

    def test_noninteger_json_anchors_are_not_silently_rounded(self):
        session = self.w.collect_session()
        session["anchors"][0]["bf_frame"] = 80.9
        self.w.restore_session(session)
        self.assertIsNone(self.w.mapping)
        self.assertEqual(self.w.anchors, [])


if __name__ == "__main__":
    unittest.main()
