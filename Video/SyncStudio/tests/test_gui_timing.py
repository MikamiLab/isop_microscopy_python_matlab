"""Headless regression checks for provenance / asynchronous preview safeguards.

Run with QT_QPA_PLATFORM=offscreen when no desktop display is available.
The test GUI never opens real user video files and launches no exports.
"""
from __future__ import annotations

import json
import os
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication, QMessageBox

from studio import Studio, blocked_set
from sync_core import Anchor


class GuiTimingSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.window = Studio()
        self.window.preview_worker.stop()
        self.window.preview_worker.wait(3000)
        self.window.schedule_render = Mock()
        self.window.confirm_discard = Mock(return_value=True)
        self.window.bf_info = {"frame_count": 20, "width": 32, "height": 32, "fps": 80}
        self.window.fluo_info = {"frame_count": 5, "width": 48, "height": 48, "fps": 20}
        for w in (self.window.bf_spin, self.window.bf_slider, self.window.trim_start, self.window.trim_end):
            w.setRange(1, 20)
            blocked_set(w, 1)
        for w in (self.window.fluo_spin, self.window.fluo_slider):
            w.setRange(1, 5)
            blocked_set(w, 1)
        self.window.clock_source.setCurrentIndex(self.window.clock_source.findData("manual"))
        self.window.loaded_paths = {"bf": "test_bf.avi", "fluo": "test_fluo.mp4", "log": ""}
        self.window.bf_path.setText("test_bf.avi")
        self.window.fluo_path.setText("test_fluo.mp4")
        self.window.log_path.clear()
        self.window.bf_times = np.arange(20) / 80.0
        self.window.frames = {
            "bf_index": 0, "fluo_index": 0,
            "overlay": np.zeros((32, 32, 3), np.uint8),
            "fluo_full": np.zeros((48, 48, 3), np.uint8),
            "view": asdict(self.window.view_settings()),
        }
        self.window.loaded = True
        self.window.render_timer.stop()
        self.window.busy_preview = False
        self.messages = patch.multiple(
            QMessageBox,
            warning=Mock(return_value=QMessageBox.StandardButton.Ok),
            information=Mock(return_value=QMessageBox.StandardButton.Ok),
            question=Mock(return_value=QMessageBox.StandardButton.Yes),
        )
        self.messages.start()

    def tearDown(self):
        self.window.dirty = False
        self.window.loading = False
        self.window.loaded = False
        self.window.render_timer.stop()
        self.window.play_timer.stop()
        self.window.close()
        self.messages.stop()

    def test_anchor_rejects_pending_preview(self):
        self.window.busy_preview = True
        self.window.add_anchor()
        self.assertEqual(self.window.anchors, [], "Do not record a correspondence while its images are pending.")

    def test_anchor_rejects_stale_display_after_decode_failure(self):
        blocked_set(self.window.bf_spin, 4)
        # No active job remains, but displayed BF is still frame 1.
        self.window.add_anchor()
        self.assertEqual(self.window.anchors, [], "Anchor must refer to the actually displayed image pair.")

    def test_anchor_accepts_current_display_and_zero_based_storage(self):
        self.window.add_anchor()
        self.assertEqual(self.window.anchors, [Anchor(0, 0)])

    def test_snapshot_does_not_silently_save_old_frame(self):
        blocked_set(self.window.bf_spin, 4)
        with patch("studio.QFileDialog.getSaveFileName", return_value=("", "")) as dialog:
            self.window.save_snapshot()
        dialog.assert_not_called()

    def test_missing_session_media_does_not_leave_pending_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            project = Path(folder) / "missing.json"
            project.write_text(json.dumps({
                "schema_version": 1,
                "paths": {"bf": "does_not_exist.avi", "fluo": "does_not_exist.mp4", "log": ""},
            }), encoding="utf-8")
            self.window.open_session(path=str(project))
        self.assertIsNone(self.window.pending_session, "Failed restore must not contaminate the next media open.")

    def test_new_media_open_discards_old_pending_restore(self):
        self.window.pending_session = {"anchors": [{"fluo_frame": 1, "bf_frame": 3}]}
        with patch("studio.Path.is_file", return_value=True), \
             patch("studio.file_fingerprint", return_value={"path": "test", "size_bytes": 1, "mtime_ns": 0}), \
             patch.object(self.window.preview_worker, "open_pair"):
            self.window.open_sources(restore=False)
        self.assertIsNone(self.window.pending_session)

    def test_unapplied_bf_clock_stays_unapplied_after_restore(self):
        session = {
            "timing": {"bf_clock_source": "manual", "manual_bf_fps": 77,
                       "bf_time_axis_applied": False, "fluo_time_axis_applied": False},
            "anchors": [{"fluo_frame": 0, "bf_frame": 1}, {"fluo_frame": 4, "bf_frame": 18}],
        }
        self.window.restore_session(session)
        self.assertIsNone(self.window.bf_times, "Loading a project must not silently apply an unconfirmed pending clock.")
        self.assertIsNone(self.window.mapping)

    def test_editing_fluorescence_clock_clears_sync_verification(self):
        self.window.anchors = [Anchor(0, 1), Anchor(4, 18)]
        self.window.rebuild_mapping()
        blocked_set(self.window.sync_verified, True)
        self.window.fluo_dt.setValue(100)
        self.assertFalse(self.window.sync_verified.isChecked())

    def test_preset_log_change_invalidates_prior_bf_clock(self):
        self.window.preset.setCurrentText("rank5 / T3")
        self.window.apply_preset()
        self.assertIsNone(self.window.bf_times, "Programmatic log-path edits need the same invalidation as typing.")

    def test_failed_fluorescence_clock_cannot_silently_export_fallback(self):
        self.window.anchors = [Anchor(0, 1), Anchor(4, 18)]
        self.window.rebuild_mapping()
        blocked_set(self.window.log_verified, True)
        self.window.fluo_time_path.setText("missing_fluorescence_timestamps.csv")
        self.window.apply_fluo_timing()
        with patch("studio.QFileDialog.getExistingDirectory", return_value="") as dialog:
            self.window.begin_export(False)
        dialog.assert_not_called()

    def test_coarse_trim_is_1_based_but_stored_anchors_are_0_based(self):
        blocked_set(self.window.trim_start, 5)
        blocked_set(self.window.trim_end, 18)
        self.window.set_coarse_anchors()
        self.assertEqual(self.window.anchors, [Anchor(0, 4), Anchor(4, 17)])
        np.testing.assert_array_equal(self.window.mapping.bf_index[[0, 4]], [4, 17])


if __name__ == "__main__":
    unittest.main()
