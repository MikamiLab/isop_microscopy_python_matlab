"""Local, non-destructive BF / fluorescence synchronization workbench.

Python 3.10--3.13; see README.md. UI frame numbers are 1-based; saved
anchors and decoder indices are 0-based. No network requests are made here.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import threading
import traceback
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt, QThread, Signal, QTimer, QRectF, QPointF
from PySide6.QtGui import QImage, QPixmap, QPainter, QColor, QPen, QFont
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QFormLayout,
    QLabel, QPushButton, QComboBox, QLineEdit, QFileDialog, QMessageBox,
    QSpinBox, QDoubleSpinBox, QSlider, QCheckBox, QTabWidget, QScrollArea,
    QSplitter, QGroupBox, QTableWidget, QTableWidgetItem, QHeaderView,
    QAbstractItemView, QDialog, QDialogButtonBox, QProgressBar,
)

from sync_core import Anchor, read_bf_log, make_uniform_times, build_mapping, mapping_rows
from media_engine import VideoReader, ViewSettings, render_views, export_bundle
from publication_export import export_publication, compose_publication, suggest_xy_crop, check_fluo_mp4_clock


APP_VERSION = "2.0.1"
APP_DIR = Path(__file__).resolve().parent
PRESETS = {
    "rank2 / T2": {
        "bf": str(APP_DIR / "inputs" / "T2" / "rec_raw_T2.avi"),
        "fluo": str(APP_DIR / "inputs" / "T2" / "threeviewT2.mp4"),
        "log": str(APP_DIR / "inputs" / "T2" / "brightfield_log.csv"),
        "fluo_times": str(APP_DIR / "timestamps" / "T2_volume_times.csv"),
    },
    "rank5 / T3": {
        "bf": str(APP_DIR / "inputs" / "T3" / "rec_rawT3.avi"),
        "fluo": str(APP_DIR / "inputs" / "T3" / "threeviewT3.mp4"),
        "log": str(APP_DIR / "inputs" / "T3" / "brightfield_log.csv"),
        "fluo_times": str(APP_DIR / "timestamps" / "T3_volume_times.csv"),
    },
}


def label(text, muted=False):
    w = QLabel(text)
    w.setWordWrap(True)
    if muted:
        w.setStyleSheet("color:#98aabd;font-size:12px;")
    return w


def button(text, slot):
    w = QPushButton(text)
    w.clicked.connect(slot)
    return w


def row(*widgets):
    w = QWidget()
    layout = QHBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    for item in widgets:
        layout.addWidget(item)
    return w


def spin(lo, hi, value=0, decimals=None, step=1):
    w = QSpinBox() if decimals is None else QDoubleSpinBox()
    w.setRange(lo, hi)
    if decimals is not None:
        w.setDecimals(decimals)
    w.setSingleStep(step)
    w.setValue(value)
    w.setKeyboardTracking(False)
    return w


def blocked_set(widget, value):
    old = widget.blockSignals(True)
    if isinstance(widget, QCheckBox):
        widget.setChecked(bool(value))
    else:
        widget.setValue(value)
    widget.blockSignals(old)


def file_fingerprint(path):
    p = Path(path)
    st = p.stat()
    return {"path": str(p.resolve()), "size_bytes": st.st_size, "mtime_ns": st.st_mtime_ns}


def exact_index(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError("プロジェクトのフレームindexは0以上の整数である必要があります。小数は丸めません。")
    return value


class ImageCanvas(QWidget):
    """Aspect-preserving view; crop and drag coordinates are native image pixels."""
    cropSelected = Signal(object)
    translated = Signal(float, float)
    scaled = Signal(float)

    def __init__(self, text="", crop_mode=False, transform_mode=False):
        super().__init__()
        self.placeholder = text
        self.pixmap = None
        self.image_size = (1, 1)
        self.crop_mode = crop_mode
        self.transform_mode = transform_mode
        self.selection = None
        self.start = None
        self.last = None
        self.setMinimumSize(180, 110)
        self.setMouseTracking(True)

    def set_image(self, bgr):
        if bgr is None:
            self.pixmap = None
        else:
            rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            self.image_size = (rgb.shape[1], rgb.shape[0])
            qimg = QImage(rgb.data, rgb.shape[1], rgb.shape[0], rgb.strides[0], QImage.Format.Format_RGB888).copy()
            self.pixmap = QPixmap.fromImage(qimg)
        self.update()

    def target_rect(self):
        iw, ih = self.image_size
        s = min(self.width() / iw, self.height() / ih)
        return QRectF((self.width() - iw * s) / 2, (self.height() - ih * s) / 2, iw * s, ih * s)

    def native_point(self, point):
        r = self.target_rect()
        w, h = self.image_size
        return QPointF(np.clip((point.x() - r.x()) * w / max(r.width(), 1), 0, w),
                       np.clip((point.y() - r.y()) * h / max(r.height(), 1), 0, h))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#070d14"))
        if self.pixmap is None:
            painter.setPen(QColor("#72849a"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.placeholder)
            return
        r = self.target_rect()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        painter.drawPixmap(r, self.pixmap, QRectF(self.pixmap.rect()))
        if self.selection is not None:
            x, y, w, h = self.selection
            iw, ih = self.image_size
            sr = QRectF(r.x() + x * r.width() / iw, r.y() + y * r.height() / ih,
                        w * r.width() / iw, h * r.height() / ih)
            painter.setPen(QPen(QColor("#50dfcb"), 2))
            painter.fillRect(sr, QColor(80, 223, 203, 30))
            painter.drawRect(sr)

    def mousePressEvent(self, event):
        if self.pixmap is None or event.button() != Qt.MouseButton.LeftButton:
            return
        if not self.target_rect().contains(event.position()):
            return
        self.start = self.native_point(event.position())
        self.last = self.start

    def mouseMoveEvent(self, event):
        if self.start is None:
            return
        p = self.native_point(event.position())
        if self.crop_mode:
            x0, y0 = min(p.x(), self.start.x()), min(p.y(), self.start.y())
            x1, y1 = max(p.x(), self.start.x()), max(p.y(), self.start.y())
            self.selection = (int(np.floor(x0)), int(np.floor(y0)),
                              int(np.ceil(x1)) - int(np.floor(x0)), int(np.ceil(y1)) - int(np.floor(y0)))
            self.update()
        elif self.transform_mode:
            self.translated.emit(p.x() - self.last.x(), p.y() - self.last.y())
        self.last = p

    def mouseReleaseEvent(self, event):
        if self.crop_mode and self.start is not None and self.selection is not None:
            if self.selection[2] > 0 and self.selection[3] > 0:
                self.cropSelected.emit(self.selection)
        self.start = self.last = None

    def wheelEvent(self, event):
        if self.transform_mode and self.pixmap is not None:
            self.scaled.emit(1.025 ** (event.angleDelta().y() / 120.0))
            event.accept()
        else:
            super().wheelEvent(event)


class CropDialog(QDialog):
    def __init__(self, frame, current, parent):
        super().__init__(parent)
        self.setWindowTitle("蛍光のXY-MIP領域を指定 — 元MP4は変更しません")
        self.resize(1050, 760)
        self.frame = frame
        h, w = frame.shape[:2]
        layout = QVBoxLayout(self)
        layout.addWidget(label("XYの画像部分だけをドラッグで囲みます。XZ/YZ・時刻・タイトルは除外してください。数値で微調整できます。"))
        self.canvas = ImageCanvas(crop_mode=True)
        self.canvas.set_image(frame)
        layout.addWidget(self.canvas, 1)
        self.fields = [spin(0, w - 1), spin(0, h - 1), spin(1, w, w), spin(1, h, h)]
        layout.addWidget(row(label("x"), self.fields[0], label("y"), self.fields[1],
                             label("幅"), self.fields[2], label("高さ"), self.fields[3]))
        self.canvas.cropSelected.connect(self.set_rect)
        for s in self.fields:
            s.valueChanged.connect(self.update_selection)
        self.set_rect(current or (0, 0, w, h))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.validate_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def set_rect(self, rect):
        for s, v in zip(self.fields, rect):
            blocked_set(s, v)
        self.update_selection()

    def update_selection(self):
        self.canvas.selection = self.get_rect()
        self.canvas.update()

    def get_rect(self):
        return tuple(s.value() for s in self.fields)

    def validate_accept(self):
        x, y, w, h = self.get_rect()
        if x + w > self.frame.shape[1] or y + h > self.frame.shape[0]:
            QMessageBox.warning(self, "範囲を確認", "指定範囲が元画像からはみ出しています。")
            return
        self.accept()


class PreviewWorker(QThread):
    opened = Signal(int, object)
    rendered = Signal(int, object)
    failed = Signal(int, str)

    def __init__(self):
        super().__init__()
        self.condition = threading.Condition()
        self.pending_open = None
        self.pending_render = None
        self.stopping = False

    def open_pair(self, token, bf, fluo):
        with self.condition:
            self.pending_open = (token, bf, fluo)
            self.pending_render = None
            self.condition.notify()

    def request(self, token, bf_index, fluo_index, view):
        with self.condition:
            self.pending_render = (token, bf_index, fluo_index, view)
            self.condition.notify()

    def stop(self):
        with self.condition:
            self.stopping = True
            self.condition.notify()

    def run(self):
        bf = fluo = None
        try:
            while True:
                with self.condition:
                    while not (self.stopping or self.pending_open or self.pending_render):
                        self.condition.wait()
                    if self.stopping:
                        return
                    if self.pending_open:
                        job = self.pending_open
                        self.pending_open = None
                        is_open = True
                    else:
                        job = self.pending_render
                        self.pending_render = None
                        is_open = False
                token = job[0]
                try:
                    if is_open:
                        if bf:
                            bf.close()
                        if fluo:
                            fluo.close()
                        bf = fluo = None
                        bf = VideoReader(job[1], cache_mb=64)
                        fluo = VideoReader(job[2], cache_mb=64)
                        first_bf, first_fluo = bf.read(0), fluo.read(0)
                        self.opened.emit(token, {"bf_info": bf.info, "fluo_info": fluo.info,
                                                "bf_raw": first_bf, "fluo_full": first_fluo})
                    elif bf is not None and fluo is not None:
                        b = bf.read(job[1])
                        f = fluo.read(job[2])
                        views = render_views(b, f, ViewSettings(**job[3]))
                        views.update(bf_raw=b, fluo_full=f, bf_index=job[1], fluo_index=job[2], view=job[3])
                        self.rendered.emit(token, views)
                except Exception as exc:
                    self.failed.emit(token, str(exc))
        finally:
            if bf:
                bf.close()
            if fluo:
                fluo.close()


class ExportWorker(QThread):
    progress = Signal(int, int)
    succeeded = Signal(object)
    failed = Signal(str)

    def __init__(self, kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.cancel = threading.Event()

    def run(self):
        try:
            kwargs = dict(self.kwargs)
            final = kwargs.pop("publication", False)
            engine = export_publication if final else export_bundle
            result = engine(**kwargs, progress=self.progress.emit, cancelled=self.cancel.is_set)
            if not final and not kwargs.get("make_videos",True):
                from publication_export import export_tracking_log
                from media_engine import _write_json
                out=Path(kwargs["outdir"])
                try:
                    tracking=export_tracking_log(out,kwargs["session"],kwargs["mapping_rows"])
                    if tracking:
                        result["metadata"]["tracking_log"]=tracking
                        _write_json(out/"export_metadata.json",result["metadata"])
                except Exception as exc:
                    (out/"INCOMPLETE.txt").write_text("Tracking log extraction failed: "+str(exc),encoding="utf-8")
                    raise
            self.succeeded.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class Studio(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"Sync Studio {APP_VERSION}  |  Brightfield × Fluorescence XY-MIP")
        self.resize(1520, 940)
        self.loaded = False
        self.loading = False
        self.busy_preview = False
        self.token = 0
        self.open_token = None
        self.frames = None
        self.bf_info = self.fluo_info = None
        self.bf_times = self.fluo_times = None
        self.log_data = None
        self.mapping = None
        self.anchors = []
        self.anchor_notes = {}
        self.crop = None
        self.loaded_paths = {}
        self.source_fingerprints = {}
        self.bf_clock_pending = True
        self.fluo_clock_pending = False
        self.fluo_pts_verified = False
        self.last_preview_error = None
        self.pending_session = None
        self.session_path = None
        self.export_worker = None
        self.dirty = False
        self.preview_worker = PreviewWorker()
        self.preview_worker.opened.connect(self.on_opened)
        self.preview_worker.rendered.connect(self.on_rendered)
        self.preview_worker.failed.connect(self.on_preview_error)
        self.preview_worker.start()
        self.render_timer = QTimer(self)
        self.render_timer.setSingleShot(True)
        self.render_timer.timeout.connect(self.request_render)
        self.play_timer = QTimer(self)
        self.play_timer.timeout.connect(self.advance_play)
        self.build_ui()
        self.apply_preset()

    def build_ui(self):
        central = QWidget()
        root = QVBoxLayout(central)
        root.setContentsMargins(15, 12, 15, 10)
        heading = label("SYNC STUDIO v2.0.1   /   BF × XY-MIP")
        heading.setStyleSheet("font-size:21px;font-weight:650;color:#e8f5fa;")
        self.preset = QComboBox()
        self.preset.addItems(list(PRESETS) + ["Custom"])
        root.addWidget(row(heading, self.preset, button("パスをセット", self.apply_preset),
                           button("プロジェクトを開く", self.open_session),
                           button("保存", self.save_session), button("使い方", self.show_help)))
        self.top_status = label("1  動画を開く  →  2  XYと位置合わせ  →  3  粗い範囲・同期点  →  4  確認・書き出し", True)
        root.addWidget(self.top_status)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.tabs = QTabWidget()
        self.tabs.setMinimumWidth(375)
        self.tabs.setMaximumWidth(520)
        self.make_source_tab()
        self.make_time_tab()
        self.make_view_tab()
        self.make_export_tab()
        split.addWidget(self.tabs)
        previews = QWidget()
        self.preview_pane = previews
        pv = QVBoxLayout(previews)
        pv.setContentsMargins(8, 0, 0, 0)
        visual = QSplitter(Qt.Orientation.Vertical)
        sources = QWidget()
        sr = QHBoxLayout(sources)
        sr.setContentsMargins(0, 0, 0, 0)
        self.bf_view = ImageCanvas("BRIGHTFIELD\n動画を開いてください")
        self.fluo_view = ImageCanvas("FLUORESCENCE XY\n三面図から領域を指定")
        self.bf_title = label("明視野（元画像）")
        self.fluo_title = label("蛍光 XY-MIP")
        for title, view in [(self.bf_title, self.bf_view), (self.fluo_title, self.fluo_view)]:
            box = QWidget()
            bl = QVBoxLayout(box)
            bl.setContentsMargins(0, 0, 0, 0)
            bl.addWidget(title)
            bl.addWidget(view, 1)
            sr.addWidget(box, 1)
        visual.addWidget(sources)
        overlay_box = QWidget()
        ov = QVBoxLayout(overlay_box)
        ov.setContentsMargins(0, 0, 0, 0)
        ov.addWidget(label("重ね合わせ  ·  ドラッグ: 明視野を移動  /  ホイール: 明視野の倍率", True))
        self.overlay_view = ImageCanvas("OVERLAY\nXYを選択し、対応する動きを探します", transform_mode=True)
        self.overlay_view.translated.connect(self.drag_bf)
        self.overlay_view.scaled.connect(self.scale_bf)
        ov.addWidget(self.overlay_view, 1)
        visual.addWidget(overlay_box)
        visual.setSizes([260, 430])
        pv.addWidget(visual, 1)
        self.bf_slider = QSlider(Qt.Orientation.Horizontal)
        self.bf_slider.setRange(1, 1)
        self.bf_spin = spin(1, 1, 1)
        self.fluo_slider = QSlider(Qt.Orientation.Horizontal)
        self.fluo_slider.setRange(1, 1)
        self.fluo_spin = spin(1, 1, 1)
        self.bf_slider.valueChanged.connect(lambda v: self.change_bf(v))
        self.bf_spin.valueChanged.connect(lambda v: self.change_bf(v))
        self.fluo_slider.valueChanged.connect(lambda v: self.change_fluo(v))
        self.fluo_spin.valueChanged.connect(lambda v: self.change_fluo(v))
        self.bf_clock_label = label("BF: —", True)
        self.fluo_clock_label = label("Fluo: —", True)
        pv.addWidget(row(label("明視野"), self.bf_slider, self.bf_spin))
        pv.addWidget(row(*[button(f"{d:+d}", lambda _=False, d=d: self.step_bf(d)) for d in [-80, -10, -1, 1, 10, 80]], self.bf_clock_label))
        pv.addWidget(row(label("蛍光"), self.fluo_slider, self.fluo_spin))
        pv.addWidget(row(*[button(f"{d:+d}", lambda _=False, d=d: self.step_fluo(d)) for d in [-10, -1, 1, 10]], self.fluo_clock_label))
        self.linked = QCheckBox("蛍光送りに明視野を同期")
        self.linked.toggled.connect(self.link_changed)
        self.play_btn = button("▶ 再生", self.toggle_play)
        self.play_rate = spin(1, 60, 10, decimals=1, step=1)
        self.play_rate.setSuffix(" fps")
        self.play_rate.valueChanged.connect(lambda _: self.play_timer.setInterval(round(1000 / self.play_rate.value())))
        self.play_rate.valueChanged.connect(self.mark_dirty)
        pv.addWidget(row(self.linked, self.play_btn, self.play_rate, label("表示速度のみ", True), button("現在の組を同期点へ", self.add_anchor)))
        self.pair_status = label("画面・表のフレーム番号は1始まりです。", True)
        pv.addWidget(self.pair_status)
        split.addWidget(previews)
        split.setSizes([425, 1100])
        root.addWidget(split, 1)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.cancel_btn = button("書き出し中止", self.cancel_export)
        self.cancel_btn.setVisible(False)
        root.addWidget(row(self.progress, self.cancel_btn))
        self.setCentralWidget(central)
        self.statusBar().showMessage("ローカル処理 / 元AVI・MP4・ログを上書きしません")

    def tab_page(self, title):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setWidget(page)
        self.tabs.addTab(area, title)
        return layout

    def path_field(self, target, kind):
        return row(target, button("…", lambda: self.browse_path(target, kind)))

    def make_source_tab(self):
        lay = self.tab_page("1 ファイル")
        self.bf_path = QLineEdit()
        self.fluo_path = QLineEdit()
        self.log_path = QLineEdit()
        self.bf_path.textChanged.connect(self.source_path_changed)
        self.fluo_path.textChanged.connect(self.source_path_changed)
        for title, edit, kind in [("明視野 AVI", self.bf_path, "video"),
                                  ("蛍光 三面図 MP4 / AVI", self.fluo_path, "video"),
                                  ("明視野ログ CSV（付属ログをセット済み）", self.log_path, "csv")]:
            lay.addWidget(label(title))
            lay.addWidget(self.path_field(edit, kind))
        self.load_btn = button("動画を開く / 再読み込み", self.open_sources)
        self.load_btn.setObjectName("primary")
        lay.addWidget(self.load_btn)
        self.source_info = label("動画本体はFドライブから読み込みます。全フレームをメモリに展開しません。", True)
        lay.addWidget(self.source_info)
        lay.addWidget(label("明視野の時間軸"))
        self.clock_source = QComboBox()
        self.clock_source.addItem("CSV timestamp（推奨）", "log")
        self.clock_source.addItem("手動fps（明示的な仮定）", "manual")
        self.first_log_id = spin(-1, 2_000_000_000, -1)
        self.first_log_id.setSpecialValueText("自動: 全行1:1")
        self.manual_bf_fps = spin(0.001, 100000, 80, decimals=6, step=1)
        form = QFormLayout()
        form.addRow("時刻の根拠", self.clock_source)
        form.addRow("AVI先頭のログframe ID", self.first_log_id)
        form.addRow("手動BF fps", self.manual_bf_fps)
        lay.addLayout(form)
        lay.addWidget(button("時間軸を検査・適用", self.apply_timing))
        self.clock_status = label("未検査", True)
        lay.addWidget(self.clock_status)
        self.log_verified = QCheckBox("AVIとログの対応（または手動fps）を確認")
        self.log_verified.toggled.connect(self.mark_dirty)
        lay.addWidget(self.log_verified)
        lay.addWidget(label("自動照合はフレーム数・番号の検査です。1行=AVIの1フレームであることまで証明しません。数が異なる場合、既知のログ開始IDを指定するか、原因を確認してください。", True))
        for w in [self.clock_source, self.first_log_id, self.manual_bf_fps]:
            signal = w.currentIndexChanged if isinstance(w, QComboBox) else w.valueChanged
            signal.connect(self.invalidate_clock)
        self.log_path.textChanged.connect(self.invalidate_clock)
        lay.addStretch()

    def make_time_tab(self):
        lay = self.tab_page("2 時間")
        lay.addWidget(label("粗いトリミング（BFの範囲だけを記録）"))
        self.trim_start = spin(1, 1, 1)
        self.trim_end = spin(1, 1, 1)
        self.trim_start.valueChanged.connect(self.mark_dirty)
        self.trim_end.valueChanged.connect(self.mark_dirty)
        lay.addWidget(row(label("開始"), self.trim_start, button("現在のBF", lambda: self.trim_start.setValue(self.bf_spin.value()))))
        lay.addWidget(row(label("終了"), self.trim_end, button("現在のBF", lambda: self.trim_end.setValue(self.bf_spin.value()))))
        lay.addWidget(button("開始 + 蛍光の実測記録長 → 仮終了", self.guess_trim_end))
        lay.addWidget(button("この範囲を蛍光の先頭・末尾に仮対応", self.set_coarse_anchors))
        lay.addWidget(button("開始時刻ヒントについて", self.jump_hint))
        lay.addWidget(label("仮対応後、開始・終盤の同じ脚の動きなどで同期点を詰めます。BFを操作すると同期連動が一時的に解除されます。", True))
        self.model = QComboBox()
        self.model.addItem("直線フィット（一定速度比・推奨）", "affine")
        self.model.addItem("同期点間を区分線形（可変速度比）", "piecewise")
        self.model.currentIndexChanged.connect(self.rebuild_mapping)
        lay.addWidget(self.model)
        self.extend_affine = QCheckBox("直線を蛍光全期間に適用（端点外挿を許可）")
        self.extend_affine.toggled.connect(self.rebuild_mapping)
        lay.addWidget(self.extend_affine)
        lay.addWidget(label("開始/終了も目視で確認すること。BF記録範囲を越える対応は不可。", True))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["蛍光 #", "BF #", "BF 秒", "残差 ms", "メモ"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMinimumHeight(150)
        self.table.cellDoubleClicked.connect(self.goto_anchor)
        lay.addWidget(self.table)
        self.note = QLineEdit()
        self.note.setPlaceholderText("目印メモ（例: 右後脚が最も縮む瞬間）")
        lay.addWidget(self.note)
        lay.addWidget(row(button("現在の組を追加/更新", self.add_anchor), button("選択点を削除", self.delete_anchor)))
        lay.addWidget(label("表をダブルクリックすると、その同期点の元フレームに移動します。2点未満では同期できません。既定はアンカー内のみ。明示的に許可した場合のみ直線外挿します。", True))
        self.map_status = label("同期点を2か所以上指定してください。", True)
        lay.addWidget(self.map_status)
        lay.addWidget(label("全同期点をBF方向に微調整（仮調整）", True))
        lay.addWidget(row(*[button(f"{d:+d} BF", lambda _=False,d=d: self.shift_anchors(d)) for d in [-8,-1,1,8]]))
        lay.addWidget(label("蛍光の実測時刻（T2/T3は付属CSVを使用）"))
        lay.addWidget(button("T2 / T3の実測時刻をセット", self.use_rank_times))
        self.fluo_dt = spin(0, 1_000_000, 0, decimals=6, step=1)
        self.fluo_dt.setSpecialValueText("未設定: フレーム番号で対応")
        self.fluo_dt.setSuffix(" ms / volume")
        self.fluo_time_path = QLineEdit()
        self.fluo_time_path.setPlaceholderText("任意: frame,timestamp のCSV（秒）")
        lay.addWidget(self.fluo_dt)
        lay.addWidget(self.path_field(self.fluo_time_path, "csv"))
        lay.addWidget(button("蛍光時間情報を適用（CSV優先）", self.apply_fluo_timing))
        self.fluo_timing_status = label("T2/T3は実測時刻を適用。未設定なら仮同期のみ。", True)
        lay.addWidget(self.fluo_timing_status)
        self.fluo_dt.valueChanged.connect(self.invalidate_fluo_clock)
        self.fluo_time_path.textChanged.connect(self.invalidate_fluo_clock)
        lay.addStretch()

    def make_view_tab(self):
        lay = self.tab_page("3 画像")
        lay.addWidget(button("三面図からXY-MIPを選択…", self.choose_crop))
        lay.addWidget(button("Movie 5形式のXY領域を自動設定", self.auto_crop))
        self.crop_status = label("XY未指定: 全体を仮表示中", True)
        lay.addWidget(self.crop_status)
        self.crop_verified = QCheckBox("XY領域と画像の向きを確認")
        self.crop_verified.toggled.connect(self.mark_dirty)
        lay.addWidget(label("XY領域と向きの最終確認チェックは「4 保存」にまとめました。", True))
        lay.addWidget(label("明視野をXYに重ねる（元画像は不変）"))
        self.scale = spin(0.01, 50, 1, decimals=4, step=0.01)
        self.dx = spin(-100000, 100000, 0, decimals=2, step=1)
        self.dy = spin(-100000, 100000, 0, decimals=2, step=1)
        self.rotation = spin(-180, 180, 0, decimals=2, step=0.5)
        self.flip_x = QCheckBox("左右反転")
        self.flip_y = QCheckBox("上下反転")
        self.bf_invert = QCheckBox("明視野の明暗を反転")
        self.bf_gain = spin(0.05, 10, 1, decimals=2, step=0.05)
        self.fluo_gain = spin(0.05, 10, 1, decimals=2, step=0.05)
        self.alpha = QSlider(Qt.Orientation.Horizontal)
        self.alpha.setRange(0, 100)
        self.alpha.setValue(55)
        self.overlay_mode = QComboBox()
        for text, data in [("半透明", "blend"), ("明視野の輪郭を重ねる", "edges"), ("チェッカーボード", "checker")]:
            self.overlay_mode.addItem(text, data)
        form = QFormLayout()
        for title, w in [("倍率（fit基準）", self.scale), ("X移動（XYのpixel）", self.dx),
                         ("Y移動（XYのpixel）", self.dy), ("回転（度）", self.rotation),
                         ("明視野の表示ゲイン", self.bf_gain), ("蛍光の表示ゲイン", self.fluo_gain),
                         ("蛍光の混合比 0–100%", self.alpha), ("表示方式", self.overlay_mode)]:
            form.addRow(title, w)
        lay.addLayout(form)
        lay.addWidget(row(self.flip_x, self.flip_y))
        lay.addWidget(self.bf_invert)
        lay.addWidget(button("位置・倍率・反転をリセット", self.reset_transform))
        lay.addWidget(button("現在の重ね合わせをPNG保存", self.save_snapshot))
        lay.addWidget(label("倍率1は縦横比を保ってBFをXY枠内に収めた大きさです。空間変換は全フレーム共通。左右反転や縮尺の違いを先に確認し、その後に時間を詰めてください。", True))
        lay.addWidget(label("別々の追跡・独立したステージ移動がある場合、1つの固定変換で全時点の位置は一致しません。変形や撮像面の違いを、時間ずれとして無理に補正しないでください。", True))
        for w in [self.scale, self.dx, self.dy, self.rotation, self.bf_gain, self.fluo_gain, self.alpha]:
            w.valueChanged.connect(self.view_changed)
        for w in [self.flip_x, self.flip_y, self.bf_invert]:
            w.toggled.connect(self.view_changed)
        self.overlay_mode.currentIndexChanged.connect(self.view_changed)
        lay.addStretch()

    def make_export_tab(self):
        lay = self.tab_page("4 保存")
        lay.addWidget(label("確認してから書き出し（3項目）"))
        lay.addWidget(self.crop_verified)
        self.sync_verified = QCheckBox("開始・中盤・終盤の同期を目視で確認")
        self.sync_verified.toggled.connect(self.mark_dirty)
        self.sync_verified.toggled.connect(self.check_visible_sync)
        lay.addWidget(self.sync_verified)
        self.fluo_verified = QCheckBox("蛍光MP4の全コマと実測時刻の対応、BFにタイマーがないことを確認")
        self.fluo_verified.toggled.connect(self.mark_dirty)
        lay.addWidget(self.fluo_verified)
        lay.addWidget(label("XYを選択し直すとXY確認が、同期点や重ね合わせの調整を変更すると同期確認が解除されます。全調整後、上の3項目を確認してください。", True))
        self.publication_bf_height = spin(15, 100, 42, decimals=1, step=2)
        self.publication_bf_height.setSuffix(" %")
        self.publication_orientation = QCheckBox("明視野の回転・反転を完成版にも適用")
        self.publication_orientation.setChecked(True)
        self.publication_layout = QComboBox()
        self.publication_layout.addItem("Movie 5準拠・余分な左余白なし", "compact")
        self.publication_layout.addItem("Movie 5の横長キャンバス (23:9)", "movie5")
        self.publication_width = spin(640, 5000, 2300, step=100)
        self.publication_max_mb = spin(5, 30, 30, decimals=1, step=1)
        form = QFormLayout()
        for title, w in [("配置", self.publication_layout), ("BF高さ（蛍光全体比）", self.publication_bf_height), ("圧縮版最大幅 px", self.publication_width), ("圧縮版上限 MB", self.publication_max_mb)]: form.addRow(title, w)
        lay.addLayout(form)
        lay.addWidget(self.publication_orientation)
        for w in (self.publication_bf_height,self.publication_width,self.publication_max_mb): w.valueChanged.connect(self.mark_dirty)
        self.publication_orientation.toggled.connect(self.mark_dirty)
        self.publication_layout.currentIndexChanged.connect(self.mark_dirty)
        lay.addWidget(button("完成版の配置をプレビュー", self.preview_publication))
        lay.addWidget(button("短い下書きMP4（現在位置から60コマ）…", lambda: self.begin_export(True, publication=True, draft=True)))
        final_btn = button("投稿版30 MB以下 + 可逆保存版を出力…", lambda: self.begin_export(True, publication=True))
        final_btn.setObjectName("primary")
        lay.addWidget(final_btn)
        lay.addWidget(label("完成版は蛍光3面図全体（左・既存タイマー）と明視野全画角（右）。輝度・XY切り抜き・重ね合わせ用位置移動は適用しません。全フレーム対応が必要。保存版はRGB可逆MP4。", True))
        lay.addWidget(label("補助出力（同期検証用。投稿用とは別）"))
        self.output_fps = spin(0.1, 240, 20, decimals=3, step=1)
        self.codec = QComboBox()
        self.codec.addItem("MJPG / AVI（閲覧用・非可逆圧縮）", "MJPG")
        self.codec.addItem("FFV1 / AVI（可逆・対応プレーヤー必要）", "FFV1")
        self.output_fps.valueChanged.connect(self.mark_dirty)
        self.codec.currentIndexChanged.connect(self.mark_dirty)
        form = QFormLayout()
        form.addRow("書出し再生fps", self.output_fps)
        form.addRow("動画形式", self.codec)
        lay.addLayout(form)
        lay.addWidget(button("プロジェクトJSONを保存", self.save_session))
        lay.addWidget(button("対応表・設定だけ書き出し…", lambda: self.begin_export(False)))
        export_btn = button("旧形式の確認用AVI 4種 + 対応表…", lambda: self.begin_export(True))
        export_btn.setObjectName("secondary")
        lay.addWidget(export_btn)
        self.export_status = label("出力先の親フォルダを選ぶと、新しいサブフォルダを作成します。", True)
        lay.addWidget(self.export_status)
        lay.addWidget(label("出力物\n• 同期した明視野（ネイティブ画角）\n• 蛍光XY-MIP\n• 重ね合わせ\n• 左右並列\n• frame_map.csv / 設定JSON / 出力説明", True))
        lay.addWidget(label("蛍光1フレームにつき、目標時刻に最も近い実在の明視野1フレームを選びます。時間方向の画素補間はしません。対象外フレームはCSVに残し、動画から除外します。", True))
        lay.addWidget(label("再生fpsは映像の速さだけを指定します。MP4のfpsを撮像レートとして自動採用しません。AVI/MP4は表示動画であり、蛍光定量用の生データではありません。", True))
        lay.addStretch()

    def mark_dirty(self, *_):
        if self.loaded:
            self.dirty = True

    def check_visible_sync(self, checked):
        if checked and (self.mapping is None or not self.preview_is_current()):
            blocked_set(self.sync_verified, False)
            QMessageBox.information(self, "表示を確認", "有効な同期設定と最新フレームの表示を確認してからチェックしてください。")

    def source_path_changed(self, *_):
        if self.loaded:
            self.mark_dirty()
            self.top_status.setText("入力パスを変更しました。表示中の動画は未変更です。「再読み込み」で切り替えてください。")

    def active_sources_match(self):
        for key, edit in [("bf", self.bf_path), ("fluo", self.fluo_path)]:
            shown = os.path.normcase(os.path.abspath(edit.text().strip().strip('"')))
            active = os.path.normcase(os.path.abspath(self.loaded_paths.get(key, "")))
            if shown != active:
                return False
        return True

    def sources_unchanged(self):
        for key, original in self.source_fingerprints.items():
            path = original["path"]
            try:
                current = file_fingerprint(path)
            except OSError:
                return False, key
            if any(original[k] != current[k] for k in ["size_bytes", "mtime_ns"]):
                return False, key
        return True, ""

    def browse_path(self, target, kind):
        filt = "CSV (*.csv);;All files (*)" if kind == "csv" else "Video (*.avi *.mp4 *.mkv *.mov);;All files (*)"
        path, _ = QFileDialog.getOpenFileName(self, "ファイルを選択", str(Path.home()), filt)
        if path:
            target.setText(path)
            target.textEdited.emit(path)

    def apply_preset(self):
        preset = PRESETS.get(self.preset.currentText())
        if preset:
            for edit, key in [(self.bf_path, "bf"), (self.fluo_path, "fluo"), (self.log_path, "log")]:
                edit.setText(preset[key])
            self.clock_source.setCurrentIndex(self.clock_source.findData("log"))
            self.first_log_id.setValue(-1)
            self.top_status.setText("パスを設定しました。「動画を開く」を押してください。既存の作業はまだ切り替わっていません。")

    def confirm_discard(self):
        if not self.dirty:
            return True
        answer = QMessageBox.question(self, "未保存の設定", "現在の設定に未保存の変更があります。破棄して続行しますか？",
                                      QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                                      QMessageBox.StandardButton.No)
        return answer == QMessageBox.StandardButton.Yes

    def open_sources(self, checked=False, restore=False):
        if self.loading or (self.export_worker and self.export_worker.isRunning()):
            return
        if not restore and not self.confirm_discard():
            return
        if not restore:
            self.pending_session = None
            self.session_path = None
        paths = {"bf": self.bf_path.text().strip().strip('"'),
                 "fluo": self.fluo_path.text().strip().strip('"'),
                 "log": self.log_path.text().strip().strip('"')}
        for key in ["bf", "fluo"]:
            if not Path(paths[key]).is_file():
                self.pending_session = None
                QMessageBox.warning(self, "動画が見つかりません", f"{key}:\n{paths[key]}\n\nFドライブの接続やファイル名を確認してください。")
                return
        self.stop_play()
        self.loaded = False
        self.loading = True
        self.render_timer.stop()
        self.token += 1
        self.open_token = self.token
        self.loaded_paths = paths
        self.source_fingerprints = {key: file_fingerprint(paths[key]) for key in ["bf", "fluo"]}
        self.last_preview_error = None
        self.load_btn.setEnabled(False)
        self.top_status.setText("動画ヘッダーと先頭フレームを読み込んでいます…")
        self.frames = None
        self.preview_worker.open_pair(self.token, paths["bf"], paths["fluo"])

    def on_opened(self, token, payload):
        if token != self.open_token:
            return
        self.loading = False
        self.load_btn.setEnabled(True)
        self.bf_info, self.fluo_info = payload["bf_info"], payload["fluo_info"]
        if self.bf_info["frame_count"] < 2 or self.fluo_info["frame_count"] < 2:
            QMessageBox.warning(self, "フレーム数", "同期には両方とも2フレーム以上が必要です。")
            return
        self.loaded = True
        self.frames = payload
        self.anchors = []
        self.anchor_notes = {}
        self.crop = None
        self.mapping = None
        self.bf_times = self.fluo_times = None
        self.bf_clock_pending = True
        self.fluo_clock_pending = False
        for s in [self.bf_slider, self.bf_spin, self.trim_start, self.trim_end]:
            s.blockSignals(True)
            s.setRange(1, self.bf_info["frame_count"])
            s.setValue(1)
            s.blockSignals(False)
        self.trim_end.setValue(self.bf_info["frame_count"])
        for s in [self.fluo_slider, self.fluo_spin]:
            s.blockSignals(True)
            s.setRange(1, self.fluo_info["frame_count"])
            s.setValue(1)
            s.blockSignals(False)
        for s in [self.linked, self.crop_verified, self.log_verified, self.sync_verified]:
            blocked_set(s, False)
        blocked_set(self.fluo_dt, 0)
        self.fluo_time_path.clear()
        self.fluo_clock_pending = False
        self.fluo_pts_verified = False
        blocked_set(self.fluo_verified, False)
        blocked_set(self.extend_affine, False)
        self.reset_transform()
        self.crop_status.setText("XY未指定: 全体を仮表示中")
        b, f = self.bf_info, self.fluo_info
        self.source_info.setText(f"BF: {b['width']}×{b['height']} / {b['frame_count']:,} frames / container {b['fps']:.6g} fps\n"
                                 f"蛍光: {f['width']}×{f['height']} / {f['frame_count']:,} frames / container {f['fps']:.6g} fps\n"
                                 "container fps は再生情報です。撮像時間とは区別します。")
        self.top_status.setText("読み込み完了。XY領域を選び、粗いBFの開始・終了を指定してください。")
        self.apply_timing()
        if self.pending_session is not None:
            session = self.pending_session
            self.pending_session = None
            self.restore_session(session)
            if self.match_rank() and not self.fluo_time_path.text().strip():
                self.use_rank_times()
                blocked_set(self.sync_verified, False)
                blocked_set(self.fluo_verified, False)
                self.top_status.setText("旧プロジェクトの同期点を維持し、実測蛍光時刻を適用しました。再確認してください。")
        else:
            rank = self.match_rank()
            if rank:
                self.use_rank_times()
                self.auto_crop()
        self.update_table()
        self.schedule_render()
        self.dirty = False

    def match_rank(self):
        # Require known preset filename (the current user can choose paths on another drive).
        name = Path(self.loaded_paths.get("fluo", "")).name.lower()
        # pathlib on Windows handles Windows paths; test alternative slash on Linux.
        name = name.replace("\\", "/").split("/")[-1]
        for rank, preset in PRESETS.items():
            if name == preset["fluo"].replace("\\", "/").split("/")[-1].lower():
                return rank
        return None

    def use_rank_times(self):
        if not self.loaded: return
        rank = self.match_rank()
        if not rank:
            QMessageBox.information(self, "対象を確認", "threeviewT2.mp4 / threeviewT3.mp4 を開くか、蛍光timestamp CSVを手動指定してください。")
            return
        if self.fluo_info["frame_count"] != 600:
            QMessageBox.warning(self, "フレーム数不一致", "今回の実測時刻は600ボリューム用です。動画を確認してください。")
            return
        self.fluo_time_path.setText(PRESETS[rank]["fluo_times"])
        self.apply_fluo_timing()

    def auto_crop(self):
        if not self.loaded: return
        crop = suggest_xy_crop(self.fluo_info["width"],self.fluo_info["height"])
        if crop is None:
            self.crop_status.setText("既知のMovie 5形式とサイズが異なります。XYを手動指定してください。")
            return
        self.crop = crop
        self.crop_status.setText(f"Movie 5形式の仮XY: {crop} — 目視確認してください")
        blocked_set(self.crop_verified, False)
        self.view_changed()

    def shift_anchors(self, delta):
        if not self.loaded or len(self.anchors)<2: return
        new=[Anchor(a.fluo_frame,a.bf_frame+int(delta)) for a in self.anchors]
        if min(a.bf_frame for a in new)<0 or max(a.bf_frame for a in new)>=self.bf_info["frame_count"]:
            QMessageBox.warning(self,"BF範囲外","明視野の範囲を越えるため移動しませんでした。")
            return
        self.anchors=new
        for a in new: self.anchor_notes[a.fluo_frame]="仮調整（全点移動、要再確認）"
        self.rebuild_mapping()
        self.linked.setChecked(True)
        self.schedule_render()

    def guess_trim_end(self):
        if self.bf_times is None or self.fluo_times is None:
            QMessageBox.information(self,"時刻を確認","両方の時間軸を適用してください。")
            return
        target = self.bf_times[self.trim_start.value()-1]+self.fluo_times[-1]-self.fluo_times[0]
        if target>self.bf_times[-1]:
            QMessageBox.warning(self,"範囲外","この開始では蛍光記録全体をカバーできません。")
            return
        end = int(np.argmin(np.abs(self.bf_times-target)))+1
        self.trim_end.setValue(end)

    def invalidate_clock(self, *_):
        if not self.loaded:
            return
        self.bf_times = None
        self.bf_clock_pending = True
        self.mapping = None
        blocked_set(self.log_verified, False)
        blocked_set(self.sync_verified, False)
        self.clock_status.setText("時間軸の設定が変更されました。「検査・適用」が必要です。")
        self.rebuild_mapping()

    def apply_timing(self):
        if not self.loaded:
            return
        try:
            self.log_data = None
            self.bf_times = None
            self.bf_clock_pending = True
            self.source_fingerprints.pop("log", None)
            if not self.active_sources_match():
                raise ValueError("動画パスに未適用の変更があります。先に再読み込みしてください。")
            if self.clock_source.currentData() == "log":
                logpath = self.log_path.text().strip().strip('"')
                before = file_fingerprint(logpath)
                self.log_data = read_bf_log(logpath)
                after = file_fingerprint(logpath)
                if before != after:
                    raise ValueError("読み込み中にログが変更されました。再検査してください。")
                first_id = None if self.first_log_id.value() < 0 else self.first_log_id.value()
                self.bf_times = self.log_data.bind(self.bf_info["frame_count"], first_id)
                self.source_fingerprints["log"] = before
                duration = float(self.bf_times[-1])
                rate = (len(self.bf_times) - 1) / duration
                self.clock_status.setText(f"ログ照合OK: {len(self.bf_times):,} frames / {duration:.6f} s / 平均 {rate:.6f} fps\n"
                                          f"encoding: {self.log_data.encoding}\n1行=1フレームの対応は下のチェックで確認してください。")
                self.loaded_paths["log"] = self.log_path.text().strip().strip('"')
            else:
                self.bf_times = make_uniform_times(self.bf_info["frame_count"], self.manual_bf_fps.value())
                self.clock_status.setText(f"手動仮定: {self.manual_bf_fps.value():.6g} fps。ログは使いません。\n"
                                          "この撮像レートが正しいことを確認してください。")
            self.bf_clock_pending = False
            blocked_set(self.log_verified, False)
        except Exception as exc:
            self.bf_times = None
            blocked_set(self.log_verified, False)
            self.clock_status.setText("時間軸未確定 — 同期・出力は停止\n" + str(exc))
        self.rebuild_mapping()

    def invalidate_fluo_clock(self, *_):
        if not self.loaded:
            return
        self.fluo_times = None
        self.fluo_clock_pending = True
        self.fluo_pts_verified = False
        blocked_set(self.fluo_verified, False)
        self.source_fingerprints.pop("fluo_timestamps", None)
        self.fluo_timing_status.setText("入力を変更しました。「適用」で確定するまで同期計算を停止します。")
        self.rebuild_mapping()

    def apply_fluo_timing(self):
        if not self.loaded:
            return
        try:
            self.fluo_clock_pending = True
            self.fluo_pts_verified = False
            blocked_set(self.fluo_verified, False)
            self.source_fingerprints.pop("fluo_timestamps", None)
            path = self.fluo_time_path.text().strip().strip('"')
            if path:
                before = file_fingerprint(path)
                data = read_bf_log(path)
                if before != file_fingerprint(path):
                    raise ValueError("読み込み中に蛍光ログが変更されました。再検査してください。")
                self.fluo_times = data.bind(self.fluo_info["frame_count"])
                self.source_fingerprints["fluo_timestamps"] = before
                self.fluo_timing_status.setText(f"蛍光timestamp適用: {len(self.fluo_times)} frames / {self.fluo_times[-1]:.6f} s")
                if Path(self.loaded_paths.get("fluo", "")).suffix.lower() == ".mp4":
                    try:
                        error = check_fluo_mp4_clock(self.loaded_paths["fluo"], self.fluo_times)
                        self.fluo_pts_verified = True
                        self.fluo_timing_status.setText(self.fluo_timing_status.text()+f"\nMP4 PTS照合OK (最大差 {error*1e6:.3f} µs)")
                    except Exception as exc:
                        self.fluo_pts_verified = False
                        self.fluo_timing_status.setText(self.fluo_timing_status.text()+"\nMP4 PTS未確認: "+str(exc)+"\n投稿版ではV3の実測時刻MP4が必要です。")
            elif self.fluo_dt.value() > 0:
                dt = self.fluo_dt.value() / 1000
                self.fluo_times = make_uniform_times(self.fluo_info["frame_count"], 1.0 / dt)
                self.fluo_timing_status.setText(f"指定撮像間隔: {dt:.9g} s / volume。全MP4フレームが各volumeに対応することを確認。")
            else:
                self.fluo_times = None
                self.fluo_timing_status.setText("実撮像時間未設定: 蛍光フレーム番号とBF時間を同期点で対応づけます。")
            self.fluo_clock_pending = False
        except Exception as exc:
            self.fluo_times = None
            self.fluo_timing_status.setText("適用失敗: " + str(exc))
        self.rebuild_mapping()

    def set_coarse_anchors(self):
        if not self.loaded:
            return
        start, end = self.trim_start.value() - 1, self.trim_end.value() - 1
        if start >= end:
            QMessageBox.warning(self, "範囲", "明視野の開始は終了より前にしてください。")
            return
        if self.anchors and QMessageBox.question(self, "同期点を置換", "既存の同期点を消して、先頭・末尾の2点を仮設定しますか？") != QMessageBox.StandardButton.Yes:
            return
        self.anchors = [Anchor(0, start), Anchor(self.fluo_info["frame_count"] - 1, end)]
        self.anchor_notes = {0: "仮開始（要微調整）", self.fluo_info["frame_count"] - 1: "仮終了（要微調整）"}
        self.rebuild_mapping()
        self.linked.setChecked(True)
        self.change_fluo(1)

    def add_anchor(self):
        if not self.loaded:
            return
        self.stop_play()
        if not self.preview_is_current():
            QMessageBox.information(self, "表示を確認", "指定したフレームの表示がまだ確定していません。描画完了後、両方の画像を確認してから同期点を登録してください。")
            return
        f, b = self.fluo_spin.value() - 1, self.bf_spin.value() - 1
        previous = [a for a in self.anchors if a.fluo_frame == f]
        if previous and QMessageBox.question(self, "同期点を更新", f"蛍光フレーム{f + 1}の対応を BF {b + 1} に更新しますか？") != QMessageBox.StandardButton.Yes:
            return
        new = [a for a in self.anchors if a.fluo_frame != f] + [Anchor(f, b)]
        new.sort(key=lambda a: a.fluo_frame)
        if any(a.bf_frame >= z.bf_frame for a, z in zip(new, new[1:])):
            QMessageBox.warning(self, "順序が逆転しています", "蛍光が進むにつれて明視野も進む必要があります。先頭/末尾の仮同期点の位置も確認してください。")
            return
        self.anchors = new
        self.anchor_notes[f] = self.note.text().strip() or "目視対応"
        self.note.clear()
        self.rebuild_mapping()

    def delete_anchor(self):
        selected = self.table.currentRow()
        if 0 <= selected < len(self.anchors):
            removed = self.anchors.pop(selected)
            self.anchor_notes.pop(removed.fluo_frame, None)
            self.rebuild_mapping()

    def goto_anchor(self, index, column=0):
        if index < len(self.anchors):
            a = self.anchors[index]
            self.linked.setChecked(False)
            self.change_fluo(a.fluo_frame + 1)
            self.change_bf(a.bf_frame + 1)

    def rebuild_mapping(self, *_):
        self.mapping = None
        if hasattr(self, "sync_verified"):
            blocked_set(self.sync_verified, False)
        if not self.loaded:
            return
        try:
            if self.bf_times is None:
                raise ValueError("明視野時間軸を検査・適用してください。")
            if self.fluo_clock_pending:
                raise ValueError("蛍光の時間入力に未適用/エラーがあります。入力を直して適用するか、空欄・0にして適用してください。")
            if len(self.anchors) < 2:
                raise ValueError("同期点を2か所以上指定してください。")
            self.mapping = build_mapping(self.fluo_info["frame_count"], self.bf_times, self.anchors,
                                         mode=self.model.currentData(), fluo_times=self.fluo_times, extend_affine=self.extend_affine.isChecked())
            n = int(np.count_nonzero(self.mapping.valid))
            r = np.asarray(self.mapping.residual_seconds)
            maxres = float(np.max(np.abs(r))) if len(r) else 0
            valid_f = np.flatnonzero(self.mapping.valid)
            d = np.diff(self.mapping.target_bf_time[valid_f])
            interval = f" / アンカー換算 {np.median(d) * 1000:.3f} ms/frame" if len(d) else ""
            diag = self.mapping.diagnostics
            affine = ""
            if self.fluo_times is not None and self.model.currentData()=="affine":
                affine = f"\nBF時刻 = {diag['affine_intercept_seconds']:.6f} + {diag['affine_slope_seconds_per_independent_axis_unit']:.9f} × 蛍光秒"
            self.map_status.setText(f"対応可能 {n}/{self.fluo_info['frame_count']} frames{interval}{affine}\n"
                                    f"同期点の最大残差 {maxres * 1000:.3f} ms。残差0でも目視の正しさは保証しません。")
        except Exception as exc:
            self.map_status.setText(str(exc))
        self.update_table()
        if self.linked.isChecked():
            self.apply_link()
        self.update_time_labels()
        self.mark_dirty()

    def update_table(self):
        self.table.setRowCount(len(self.anchors))
        residuals = np.asarray(self.mapping.residual_seconds) if self.mapping is not None else []
        for i, a in enumerate(self.anchors):
            t = f"{self.bf_times[a.bf_frame]:.5f}" if self.bf_times is not None else "—"
            residual = f"{residuals[i] * 1000:+.3f}" if i < len(residuals) else "—"
            values = [str(a.fluo_frame + 1), str(a.bf_frame + 1), t, residual, self.anchor_notes.get(a.fluo_frame, "")]
            for j, value in enumerate(values):
                self.table.setItem(i, j, QTableWidgetItem(value))

    def jump_hint(self):
        QMessageBox.information(self, "開始位置を実画像で確認",
                                "公開版には実験固有の開始フレーム推定値を含めていません。\n"
                                "実際の動きを見比べて対応するフレームを指定してください。")

    def change_bf(self, value):
        if not self.loaded:
            return
        value = int(np.clip(value, 1, self.bf_info["frame_count"]))
        blocked_set(self.bf_slider, value)
        blocked_set(self.bf_spin, value)
        blocked_set(self.linked, False)
        self.stop_play()
        self.update_time_labels()
        self.schedule_render()

    def change_fluo(self, value):
        if not self.loaded:
            return
        value = int(np.clip(value, 1, self.fluo_info["frame_count"]))
        blocked_set(self.fluo_slider, value)
        blocked_set(self.fluo_spin, value)
        if self.linked.isChecked():
            self.apply_link()
        self.update_time_labels()
        self.schedule_render()

    def step_bf(self, delta):
        self.change_bf(self.bf_spin.value() + delta)

    def step_fluo(self, delta):
        self.change_fluo(self.fluo_spin.value() + delta)

    def link_changed(self, checked):
        if checked:
            self.apply_link()
        self.update_time_labels()
        self.schedule_render()

    def apply_link(self):
        f = self.fluo_spin.value() - 1
        if self.mapping is not None and self.mapping.valid[f]:
            b = int(self.mapping.bf_index[f]) + 1
            blocked_set(self.bf_spin, b)
            blocked_set(self.bf_slider, b)

    def update_time_labels(self):
        if not self.loaded:
            return
        b, f = self.bf_spin.value() - 1, self.fluo_spin.value() - 1
        bt = f"{self.bf_times[b]:.5f} s" if self.bf_times is not None else "時間未確定"
        ft = f"{self.fluo_times[f]:.5f} s" if self.fluo_times is not None else "撮像秒数未設定"
        self.bf_clock_label.setText(f"{bt}")
        self.fluo_clock_label.setText(ft)
        if self.linked.isChecked():
            if self.mapping is not None and self.mapping.valid[f]:
                err = self.mapping.time_error_seconds[f] * 1000
                self.pair_status.setText(f"同期表示: 蛍光 {f+1} ↔ BF {b+1}  /  最近傍選択誤差 {err:+.3f} ms（同期精度そのものではありません）")
            else:
                self.pair_status.setText("この蛍光フレームには対応がありません。BFは前位置のままです（同期画像ではありません）。")
        else:
            self.pair_status.setText(f"独立操作: 蛍光 {f+1} / BF {b+1}  — 動きが一致したら「現在の組を同期点へ」")

    def view_settings(self):
        return ViewSettings(crop=self.crop, scale=self.scale.value(), dx=self.dx.value(), dy=self.dy.value(),
                            rotation=self.rotation.value(), flip_x=self.flip_x.isChecked(), flip_y=self.flip_y.isChecked(),
                            alpha=self.alpha.value() / 100, bf_invert=self.bf_invert.isChecked(),
                            bf_gain=self.bf_gain.value(), fluo_gain=self.fluo_gain.value(),
                            overlay_mode=self.overlay_mode.currentData())

    def view_changed(self, *_):
        self.mark_dirty()
        if hasattr(self, "sync_verified"):
            blocked_set(self.sync_verified, False)
        self.schedule_render()

    def drag_bf(self, dx, dy):
        blocked_set(self.dx, self.dx.value() + dx)
        blocked_set(self.dy, self.dy.value() + dy)
        self.view_changed()

    def scale_bf(self, factor):
        self.scale.setValue(self.scale.value() * factor)

    def reset_transform(self):
        for widget, value in [(self.scale, 1), (self.dx, 0), (self.dy, 0), (self.rotation, 0),
                              (self.flip_x, False), (self.flip_y, False), (self.bf_invert, False),
                              (self.bf_gain, 1), (self.fluo_gain, 1), (self.alpha, 55)]:
            blocked_set(widget, value)
        self.view_changed()

    def choose_crop(self):
        if not self.frames:
            QMessageBox.information(self, "動画を開いてください", "先に両方の動画を読み込んでください。")
            return
        self.stop_play()
        dialog = CropDialog(self.frames["fluo_full"], self.crop, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.crop = dialog.get_rect()
            self.crop_status.setText(f"XY: x={self.crop[0]}, y={self.crop[1]}, 幅={self.crop[2]}, 高さ={self.crop[3]}")
            blocked_set(self.crop_verified, False)
            blocked_set(self.sync_verified, False)
            self.view_changed()

    def schedule_render(self):
        if self.loaded:
            self.token += 1
            self.busy_preview = True
            self.render_timer.start(35)

    def request_render(self):
        if not self.loaded:
            return
        self.busy_preview = True
        self.preview_worker.request(self.token, self.bf_spin.value() - 1, self.fluo_spin.value() - 1,
                                    asdict(self.view_settings()))

    def on_rendered(self, token, payload):
        if token != self.token or not self.loaded:
            return
        self.busy_preview = False
        self.last_preview_error = None
        self.frames = payload
        self.bf_view.set_image(payload["bf_raw"])
        self.fluo_view.set_image(payload["fluo"])
        self.overlay_view.set_image(payload["overlay"])
        self.bf_title.setText(f"明視野（元画像） / frame {payload['bf_index'] + 1:,}")
        self.fluo_title.setText(f"蛍光 XY-MIP / frame {payload['fluo_index'] + 1:,}" + ("  [XY未指定]" if self.crop is None else ""))

    def on_preview_error(self, token, message):
        expected = self.open_token if self.loading else self.token
        if token != expected:
            return
        self.busy_preview = False
        self.last_preview_error = message
        self.stop_play()
        if self.loading:
            self.loading = False
            self.loaded = False
            self.load_btn.setEnabled(True)
            self.pending_session = None
        self.top_status.setText("読み込み/表示エラー: " + message)
        QMessageBox.warning(self, "動画エラー", message + "\n\n別フレームに移動するか、元動画のコーデック/破損を確認してください。")

    def preview_is_current(self):
        return bool(self.loaded and self.frames and not self.busy_preview and
                    not self.render_timer.isActive() and not self.last_preview_error and
                    self.frames.get("bf_index") == self.bf_spin.value() - 1 and
                    self.frames.get("fluo_index") == self.fluo_spin.value() - 1 and
                    self.frames.get("view") == asdict(self.view_settings()))

    def toggle_play(self):
        if self.play_timer.isActive():
            self.stop_play()
        elif self.loaded:
            self.play_btn.setText("■ 停止")
            self.play_timer.start(round(1000 / self.play_rate.value()))

    def stop_play(self):
        self.play_timer.stop()
        if hasattr(self, "play_btn"):
            self.play_btn.setText("▶ 再生")

    def advance_play(self):
        if self.busy_preview or self.render_timer.isActive():
            return
        if self.fluo_spin.value() >= self.fluo_info["frame_count"]:
            self.stop_play()
        else:
            self.change_fluo(self.fluo_spin.value() + 1)

    def collect_session(self):
        fingerprints = dict(self.source_fingerprints)
        fp = self.fluo_time_path.text().strip().strip('"')
        return {"schema_version": 1, "app_version": APP_VERSION,
                "saved_at_local": datetime.now().astimezone().isoformat(),
                "index_convention": "UI and frame1 columns are 1-based; anchors and index0 are 0-based",
                "paths": dict(self.loaded_paths), "source_fingerprints": fingerprints,
                "video_metadata": {"bf": self.bf_info, "fluo": self.fluo_info},
                "view": asdict(self.view_settings()),
                "anchors": [dict(asdict(a), note=self.anchor_notes.get(a.fluo_frame, "")) for a in self.anchors],
                "model": self.model.currentData(), "extend_affine": self.extend_affine.isChecked(), "trim_bf_frame1": [self.trim_start.value(), self.trim_end.value()],
                "timing": {"bf_clock_source": self.clock_source.currentData(),
                           "bf_log_input_path": self.log_path.text().strip().strip('"'),
                           "first_log_frame_id": None if self.first_log_id.value() < 0 else self.first_log_id.value(),
                           "manual_bf_fps": self.manual_bf_fps.value(),
                           "fluo_dt_s": self.fluo_dt.value() / 1000,
                           "fluo_timestamps_path": fp,
                           "bf_time_axis_applied": self.bf_times is not None,
                           "fluo_time_axis_applied": self.fluo_times is not None,
                           "bf_clock_pending": self.bf_clock_pending,
                           "fluo_clock_pending": self.fluo_clock_pending},
                "ui": {"bf_frame1": self.bf_spin.value(), "fluo_frame1": self.fluo_spin.value(),
                       "linked": self.linked.isChecked(), "play_fps": self.play_rate.value()},
                "verification": {"log": self.log_verified.isChecked(), "crop": self.crop_verified.isChecked(),
                                 "sync": self.sync_verified.isChecked(), "fluo": self.fluo_verified.isChecked()},
                "export": {"playback_fps": self.output_fps.value(), "codec": self.codec.currentData(), "publication": self.publication_options()},
                "limitations": ["manual temporal anchors; not hardware-trigger synchronization",
                                "fluorescence video playback fps is not acquisition fps",
                                "fixed spatial transform; RGB display data, not raw intensity measurements",
                                "fingerprints use size/mtime, not cryptographic content hashes"]}

    def save_session(self):
        if not self.loaded:
            QMessageBox.information(self, "保存", "動画を開いてから設定を保存してください。")
            return False
        if not self.active_sources_match():
            QMessageBox.warning(self, "未適用の動画パス", "表示中の動画と入力パスが異なります。再読み込みするか、元のパスに戻してから保存してください。")
            return False
        unchanged, key = self.sources_unchanged()
        if not unchanged:
            QMessageBox.warning(self, "入力ファイルが変化", key + "が読み込み後に変更/移動されました。再読み込みして確認してください。")
            return False
        default = str(self.session_path or Path(self.loaded_paths["bf"]).parent / "sync_project.json")
        path, _ = QFileDialog.getSaveFileName(self, "作業をJSON保存", default, "JSON (*.json)")
        if not path:
            return False
        try:
            path = self.validate_output_path(path, ".json")
            Path(path).write_text(json.dumps(self.collect_session(), ensure_ascii=False, indent=2), encoding="utf-8")
            self.session_path = Path(path)
            self.dirty = False
            self.statusBar().showMessage("設定を保存しました: " + path, 12000)
            return True
        except Exception as exc:
            QMessageBox.warning(self, "保存失敗", str(exc))
            return False

    def open_session(self, checked=False, path=None):
        if self.loading or (self.export_worker and self.export_worker.isRunning()):
            return
        if not self.confirm_discard():
            return
        if not path:
            path, _ = QFileDialog.getOpenFileName(self, "プロジェクトJSONを開く", str(APP_DIR), "JSON (*.json)")
        if not path:
            return
        try:
            session = json.loads(Path(path).read_text(encoding="utf-8"))
            if session.get("schema_version") != 1:
                raise ValueError("未対応のプロジェクト形式です。")
            paths = session["paths"]
            for key, edit in [("bf", self.bf_path), ("fluo", self.fluo_path), ("log", self.log_path)]:
                raw = paths.get(key, "")
                p = Path(raw)
                if raw and not p.is_absolute():
                    raw = str((Path(path).parent / p).resolve())
                edit.setText(raw)
            timing = session.get("timing", {})
            for key in ["bf_log_input_path", "fluo_timestamps_path"]:
                raw = timing.get(key, "")
                if raw and not Path(raw).is_absolute():
                    timing[key] = str((Path(path).parent / raw).resolve())
            self.pending_session = session
            self.session_path = Path(path)
            self.preset.setCurrentText("Custom")
            self.open_sources(restore=True)
        except Exception as exc:
            self.pending_session = None
            QMessageBox.warning(self, "読込失敗", str(exc))

    def restore_session(self, s):
        try:
            t = s.get("timing", {})
            self.log_path.setText(t.get("bf_log_input_path", self.loaded_paths.get("log", "")))
            self.clock_source.setCurrentIndex(max(0, self.clock_source.findData(t.get("bf_clock_source", "log"))))
            blocked_set(self.first_log_id, -1 if t.get("first_log_frame_id") is None else t["first_log_frame_id"])
            blocked_set(self.manual_bf_fps, t.get("manual_bf_fps", 80))
            self.apply_timing()
            if not t.get("bf_time_axis_applied", True) or t.get("bf_clock_pending", False):
                self.invalidate_clock()
            blocked_set(self.fluo_dt, t.get("fluo_dt_s", 0) * 1000)
            self.fluo_time_path.setText(t.get("fluo_timestamps_path", ""))
            if t.get("fluo_time_axis_applied", False):
                self.apply_fluo_timing()
            elif t.get("fluo_clock_pending", bool(t.get("fluo_dt_s", 0) or t.get("fluo_timestamps_path"))):
                self.invalidate_fluo_clock()
            else:
                self.fluo_times = None
                self.fluo_clock_pending = False
            v = s.get("view", {})
            self.crop = tuple(v["crop"]) if v.get("crop") is not None else None
            for name in ["scale", "dx", "dy", "rotation", "flip_x", "flip_y", "bf_invert", "bf_gain", "fluo_gain"]:
                if name in v:
                    blocked_set(getattr(self, name), v[name])
            blocked_set(self.alpha, round(v.get("alpha", .55) * 100))
            self.overlay_mode.setCurrentIndex(max(0, self.overlay_mode.findData(v.get("overlay_mode", "blend"))))
            self.anchors = [Anchor(exact_index(a["fluo_frame"]), exact_index(a["bf_frame"])) for a in s.get("anchors", [])]
            if any(a.fluo_frame < 0 or a.fluo_frame >= self.fluo_info["frame_count"] or
                   a.bf_frame < 0 or a.bf_frame >= self.bf_info["frame_count"] for a in self.anchors):
                raise ValueError("保存された同期点が現在の動画範囲外です。動画を取り違えていないか確認してください。")
            self.anchor_notes = {exact_index(a["fluo_frame"]): a.get("note", "") for a in s.get("anchors", [])}
            for widget, val in zip([self.trim_start, self.trim_end], s.get("trim_bf_frame1", [1, self.bf_info["frame_count"]])):
                blocked_set(widget, val)
            self.model.setCurrentIndex(max(0, self.model.findData(s.get("model", "affine"))))
            blocked_set(self.extend_affine,s.get("extend_affine",False))
            self.rebuild_mapping()
            ui = s.get("ui", {})
            self.change_fluo(ui.get("fluo_frame1", 1))
            self.change_bf(ui.get("bf_frame1", 1))
            self.linked.setChecked(ui.get("linked", False))
            self.play_rate.setValue(ui.get("play_fps", 10))
            ex = s.get("export", {})
            self.output_fps.setValue(ex.get("playback_fps", 20))
            self.codec.setCurrentIndex(max(0, self.codec.findData(ex.get("codec", "MJPG"))))
            po = ex.get("publication", {})
            self.publication_bf_height.setValue(po.get("bf_height_fraction",.42)*100)
            self.publication_orientation.setChecked(po.get("use_orientation",True))
            self.publication_layout.setCurrentIndex(max(0,self.publication_layout.findData(po.get("layout","compact"))))
            self.publication_width.setValue(po.get("compressed_width",2300))
            self.publication_max_mb.setValue(po.get("max_mb",30))
            self.crop_status.setText(f"XY: {self.crop}" if self.crop else "XY未指定")
            changed = []
            for key, old in s.get("source_fingerprints", {}).items():
                current_path = self.loaded_paths.get(key) if key != "fluo_timestamps" else self.fluo_time_path.text()
                if not current_path or not Path(current_path).is_file():
                    changed.append(key)
                else:
                    new = file_fingerprint(current_path)
                    if any(old.get(k) != new.get(k) for k in ["size_bytes", "mtime_ns"]):
                        changed.append(key)
            verified = s.get("verification", {})
            for key, widget in [("log", self.log_verified), ("crop", self.crop_verified), ("sync", self.sync_verified)]:
                valid_state = self.bf_times is not None if key == "log" else (self.crop is not None if key == "crop" else self.mapping is not None)
                blocked_set(widget, verified.get(key, False) and not changed and valid_state)
            blocked_set(self.fluo_verified, verified.get("fluo",False) and not changed and self.fluo_times is not None)
            if changed:
                QMessageBox.warning(self, "入力が変更されています", "サイズ/更新日時が異なる入力: " + ", ".join(changed) + "\n確認チェックを解除しました。")
            self.top_status.setText("プロジェクトを復元しました。表示と対応を確認してください。")
        except Exception as exc:
            self.anchors = []
            self.anchor_notes = {}
            self.mapping = None
            for w in [self.log_verified, self.crop_verified, self.sync_verified]:
                blocked_set(w, False)
            QMessageBox.warning(self, "復元時の確認", str(exc) + "\n同期点はクリアしました。入力を確認してください。")

    def save_snapshot(self):
        if not self.frames or "overlay" not in self.frames:
            return
        if not self.preview_is_current():
            QMessageBox.information(self, "表示更新中", "表示が更新されてから保存してください。")
            return
        path, _ = QFileDialog.getSaveFileName(self, "表示PNGを保存", "sync_overlay.png", "PNG (*.png)")
        if path:
            try:
                path = self.validate_output_path(path, ".png")
                success, data = cv2.imencode(".png", self.frames["overlay"])
                if not success:
                    raise ValueError("PNG encode failed")
                Path(path).write_bytes(data.tobytes())
            except Exception as exc:
                QMessageBox.warning(self, "保存失敗", str(exc))

    def validate_output_path(self, path, suffix):
        p = Path(path)
        if p.suffix and p.suffix.lower() != suffix:
            raise ValueError(f"保存先の拡張子は {suffix} にしてください。元動画・ログには保存しません。")
        if not p.suffix:
            p = p.with_suffix(suffix)
            if p.exists() and QMessageBox.question(self, "上書き確認", str(p) + " は存在します。上書きしますか？") != QMessageBox.StandardButton.Yes:
                raise ValueError("保存を中止しました。")
        sources = list(self.loaded_paths.values()) + [self.fluo_time_path.text().strip()]
        for source in sources:
            if source and p.resolve() == Path(source).resolve():
                raise ValueError("入力ファイルと同じパスには保存できません。")
        return str(p)

    def publication_options(self):
        return dict(bf_height_fraction=self.publication_bf_height.value()/100,
                    use_orientation=self.publication_orientation.isChecked(),
                    layout=self.publication_layout.currentData(),compressed_width=self.publication_width.value(),max_mb=self.publication_max_mb.value())

    def preview_publication(self):
        if not self.preview_is_current():
            QMessageBox.information(self,"表示を確認","最新の画像の表示を確認してからプレビューしてください。")
            return
        self.stop_play()
        o=self.publication_options()
        frame=compose_publication(self.frames["fluo_full"],self.frames["bf_raw"],self.view_settings(),o["bf_height_fraction"],o["use_orientation"],o["layout"])
        dlg=QDialog(self);dlg.setWindowTitle("完成版のレイアウト（現在の組）");dlg.resize(1200,760)
        lay=QVBoxLayout(dlg);canvas=ImageCanvas();canvas.set_image(frame);lay.addWidget(canvas,1)
        lay.addWidget(label(f"保存版: {frame.shape[1]} × {frame.shape[0]} px / 蛍光全体を保持。現在のBFが同期済みかは別途確認。", True))
        lay.addWidget(button("閉じる",dlg.accept));dlg.exec()

    def begin_export(self, make_videos, publication=False, draft=False):
        if self.export_worker and self.export_worker.isRunning():
            return
        if not self.active_sources_match():
            QMessageBox.warning(self, "未適用の動画パス", "入力欄と表示中の動画が異なります。先に再読み込みしてください。")
            return
        unchanged, key = self.sources_unchanged()
        if not unchanged:
            QMessageBox.warning(self, "入力ファイルが変化", key + "が読み込み後に変更/移動されました。再読み込みして確認してください。")
            return
        if not self.loaded or self.mapping is None or not np.any(self.mapping.valid):
            QMessageBox.warning(self, "同期未設定", "有効な時間軸と2か所以上の同期点が必要です。")
            return
        if not self.log_verified.isChecked():
            QMessageBox.warning(self, "時間軸の確認", "ファイルタブでAVIとログの対応（または手動fps）を確認してください。")
            return
        if make_videos:
            missing = []
            if self.crop is None:
                missing.append("XY領域が未指定です。「3 画像」でXY-MIP領域を指定してください。")
            if not self.crop_verified.isChecked():
                missing.append("「4 保存」の『XY領域と画像の向きを確認』が未チェックです。")
            if not draft and not self.sync_verified.isChecked():
                missing.append("「4 保存」の『開始・中盤・終盤の同期を目視で確認』が未チェックです。")
            if missing:
                self.stop_play()
                self.tabs.setCurrentIndex(2 if self.crop is None else 3)
                QMessageBox.warning(self, "確認が必要です", "\n\n".join(missing))
                return
        if publication:
            if self.fluo_times is None or not self.fluo_time_path.text().strip():
                QMessageBox.warning(self,"蛍光時刻","撮像実測timestamp CSVを適用してください。")
                return
            if not np.all(self.mapping.valid):
                QMessageBox.warning(self,"全期間の対応が必要","先頭から末尾までの全フレームを対応させてください。直線の外挿を明示的に許可するか、アンカーを追加してください。")
                return
            if self.clock_source.currentData() != "log":
                QMessageBox.warning(self,"BFログ","投稿版にはBF実測ログを使用してください。")
                return
            if Path(self.loaded_paths["fluo"]).suffix.lower()==".mp4" and not self.fluo_pts_verified:
                QMessageBox.warning(self,"MP4実測時刻","V3のMP4 PTSと実測時刻の一致を確認できていません。正しい動画とtimestampを選んでください。")
                return
            if not self.fluo_verified.isChecked():
                QMessageBox.warning(self,"入力確認","「4 保存」の『蛍光MP4の全コマと実測時刻の対応、BFにタイマーがないことを確認』が未チェックです。")
                return
            if not draft and (len(self.anchors)<3 or any("仮" in self.anchor_notes.get(a.fluo_frame, "") for a in self.anchors)):
                if QMessageBox.question(self,"同期点の確認","同期点が3点未満、または仮アンカーが残っています。開始・中盤・終了の動きを確認しましたか？\n可能なら3点以上の実イベントを登録してください。続行しますか？") != QMessageBox.StandardButton.Yes:
                    return
        self.stop_play()
        parent = QFileDialog.getExistingDirectory(self, "出力先の親フォルダを選択", str(Path(self.loaded_paths["bf"]).parent))
        if not parent:
            return
        rank = self.match_rank()
        tag = ("T2_" if rank == "rank2 / T2" else "T3_" if rank == "rank5 / T3" else "") if publication else ""
        outdir = Path(parent) / (tag+datetime.now().strftime("sync_export_%Y%m%d_%H%M%S_%f"))
        rows = mapping_rows(self.mapping, self.bf_times, self.fluo_times)
        # Record original log frame IDs as well as AVI decoder ordinals.
        if self.log_data is not None and self.clock_source.currentData() == "log":
            first_id = int(self.log_data.frame_ids[0]) if self.first_log_id.value() < 0 else self.first_log_id.value()
            startpos = int(np.searchsorted(self.log_data.frame_ids, first_id))
            for r in rows:
                if r["valid"]:
                    log_index = startpos + int(r["bf_index0"])
                    r["bf_log_frame_id"] = int(self.log_data.frame_ids[log_index])
                    r["bf_log_timestamp_s"] = float(self.log_data.timestamps[log_index])
                else:
                    r["bf_log_frame_id"] = ""
                    r["bf_log_timestamp_s"] = ""
        kwargs = dict(bf_path=self.loaded_paths["bf"], fluo_path=self.loaded_paths["fluo"], outdir=str(outdir),
                      mapping_rows=rows, settings=self.view_settings(), playback_fps=self.output_fps.value(),
                      make_videos=make_videos, codec=self.codec.currentData(), session=self.collect_session())
        kwargs["session"]["alignment_diagnostics"] = self.mapping.diagnostics
        if publication:
            kwargs.update(publication=True,draft=draft,draft_start=self.fluo_spin.value()-1,**self.publication_options())
        self.export_worker = ExportWorker(kwargs)
        self.export_worker.progress.connect(self.on_export_progress)
        self.export_worker.succeeded.connect(lambda result: self.finish_export(True, str(outdir)))
        self.export_worker.failed.connect(lambda msg: self.finish_export(False, msg))
        self.tabs.setEnabled(False)
        self.preview_pane.setEnabled(False)
        self.load_btn.setEnabled(False)
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.cancel_btn.setVisible(True)
        self.cancel_btn.setText("書き出し中止")
        self.export_status.setText("書き出し中: " + str(outdir))
        self.export_worker.start()

    def on_export_progress(self, done, total):
        self.progress.setMaximum(max(1, total))
        self.progress.setValue(done)

    def finish_export(self, success, message):
        self.tabs.setEnabled(True)
        self.preview_pane.setEnabled(True)
        self.load_btn.setEnabled(True)
        self.progress.setVisible(False)
        self.cancel_btn.setVisible(False)
        if success:
            self.export_status.setText("書き出し完了: " + message)
            QMessageBox.information(self, "書き出し完了", "出力先:\n" + message + "\n\nframe_map.csvと出力説明も保存しました。元動画は変更していません。")
        else:
            self.export_status.setText("未完了: " + message)
            QMessageBox.warning(self, "書き出し未完了", message + "\n部分出力は未完了として残ります。完成版として使用しないでください。")

    def cancel_export(self):
        if self.export_worker:
            self.export_worker.cancel.set()
            self.cancel_btn.setText("安全に停止しています…")

    def show_help(self):
        QMessageBox.information(self, "最短の手順", "1. rank2またはrank5をセットして動画を開く。ログ照合と対応を確認。\n"
            "2. 画像タブで三面図のXYだけを囲む。反転・倍率・移動でBFを重ねる。\n"
            "3. 蛍光の先頭/末尾に相当するBFを探し、開始/終了を設定して仮対応。\n"
            "4. 同じ動きを探し、BFを±1で微調整 → 現在の組を同期点へ。\n"
            "5. 開始・中盤・終盤を再生して確認。必要なら同期点を追加。\n"
            "6. JSON保存、確認チェック、対応表または動画を書き出し。\n\n"
            "BFを動かすと独立操作になります。再び同期で送りたいときは下の同期チェックをON。\n"
            "MP4の再生fpsを撮像fpsとしては使いません。詳しくは付属README.md。")

    def closeEvent(self, event):
        if self.export_worker and self.export_worker.isRunning():
            QMessageBox.information(self, "書き出し中", "中止ボタンで書き出しを停止してから閉じてください。")
            event.ignore()
            return
        if self.dirty:
            result = QMessageBox.question(self, "設定の保存", "未保存の変更があります。保存して閉じますか？",
                QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Save)
            if result == QMessageBox.StandardButton.Cancel or (result == QMessageBox.StandardButton.Save and not self.save_session()):
                event.ignore()
                return
        self.stop_play()
        self.preview_worker.stop()
        if not self.preview_worker.wait(4000):
            self.centralWidget().setEnabled(False)
            self.dirty = False
            self.preview_worker.finished.connect(self.close)
            self.statusBar().showMessage("デコーダーの終了を待っています。完了すると自動で閉じます。")
            event.ignore()
            return
        event.accept()


STYLE = """
QWidget { background:#121c29; color:#e3ecf4; font-family:'Yu Gothic UI','Meiryo','DejaVu Sans'; font-size:13px; }
QMainWindow, QDialog { background:#121c29; }
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox { background:#0d1622; border:1px solid #35465c; padding:5px; border-radius:4px; }
QPushButton { background:#26394e; border:1px solid #3c526a; border-radius:5px; padding:7px 9px; }
QPushButton:hover { background:#365570; }
QPushButton:disabled { color:#687789; background:#1a2533; }
QPushButton#primary { background:#135f60; border-color:#2ba69f; font-weight:600; }
QCheckBox { spacing:7px; }
QCheckBox::indicator { width:16px; height:16px; }
QTabBar::tab { background:#1c2c3e; padding:9px 10px; border:1px solid #344359; }
QTabBar::tab:selected { background:#20464d; border-bottom:2px solid #58d6c5; }
QTabWidget::pane { border:1px solid #344359; }
QScrollArea { border:0; }
QTableWidget { background:#0b1521; gridline-color:#2b3c50; }
QHeaderView::section { background:#22344a; padding:5px; border:1px solid #35455a; }
QSlider::groove:horizontal { height:5px; background:#35465a; border-radius:2px; }
QSlider::handle:horizontal { width:14px; height:14px; margin:-5px 0; background:#54d2bd; border-radius:6px; }
QSplitter::handle { background:#25374a; }
QProgressBar { border:1px solid #3a5166; text-align:center; }
QProgressBar::chunk { background:#24877e; }
QStatusBar { color:#8fa6ba; }
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=str)
    parser.add_argument("--smoke-test", action="store_true", help="Open Qt offscreen, then exit (test only)")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    app.setStyleSheet(STYLE)
    app.setApplicationName("Sync Studio")
    window = Studio()
    window.show()
    if args.project:
        QTimer.singleShot(50, lambda: window.open_session(path=args.project))
    if args.smoke_test:
        QTimer.singleShot(350, window.close)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
