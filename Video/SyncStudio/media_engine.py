"""Video decoding, display registration, and non-destructive synchronized export.

Only decoded RGB video is handled here; this module is not a fluorescence
quantification pipeline. Every VideoReader belongs to one thread. Create a
separate instance in a preview or export worker rather than sharing a decoder.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import asdict, dataclass
import csv
import json
import math
from numbers import Integral
from pathlib import Path
from typing import Callable

import cv2
import numpy as np


class MediaError(RuntimeError):
    """An unsupported, unreadable, or inconsistent video was encountered."""


class ExportCancelled(RuntimeError):
    """Export was cancelled; any existing output is explicitly incomplete."""


class VideoReader:
    """A bounded-memory, 0-based frame reader, never a shared-thread decoder.

    Short forward jumps decode/grab sequentially. Larger/backward jumps ask the
    backend to seek, then check the reported next-frame position. This catches
    common failed seeks but cannot independently prove a damaged container's
    metadata correct. Corrupt/undecodable frames raise, never silently repeat.
    """

    def __init__(self, path: str | Path, cache_mb: float = 128):
        self.path = str(path)
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_bytes = 0
        if not math.isfinite(float(cache_mb)) or cache_mb < 0:
            raise ValueError("cache_mb must be finite and non-negative")
        self._cache_limit = int(float(cache_mb) * 1024 * 1024)
        self._next = 0
        self._closed = False
        self._cap = cv2.VideoCapture(self.path, cv2.CAP_FFMPEG)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = cv2.VideoCapture(self.path)
        if not self._cap.isOpened():
            self._cap.release()
            raise MediaError(f"Cannot open video: {self.path}\nCheck the path and codec.")
        count_value = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        width_value = self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height_value = self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if any(not math.isfinite(v) or v <= 0 for v in
               (count_value, width_value, height_value)):
            self._cap.release()
            raise MediaError(f"Video has no reliable frame count/dimensions: {self.path}")
        try:
            backend = self._cap.getBackendName()
        except cv2.error:
            backend = "unknown"
        fps = float(self._cap.get(cv2.CAP_PROP_FPS))
        self.info = {
            "width": int(round(width_value)), "height": int(round(height_value)),
            "frame_count": int(round(count_value)),
            "fps": fps if math.isfinite(fps) and fps > 0 else 0.0,
            "backend": backend,
        }

    def _check_position(self, expected_next: int) -> None:
        reported = float(self._cap.get(cv2.CAP_PROP_POS_FRAMES))
        # Some backends do not implement this property and report zero.
        if math.isfinite(reported) and reported > 0 and abs(reported - expected_next) > 0.51:
            raise MediaError(
                f"Decoder position mismatch in {Path(self.path).name}: "
                f"expected next index {expected_next}, backend reports {reported:g}. "
                "No substitute frame was used. Re-encode/index the source before use."
            )

    def read(self, index: int) -> np.ndarray:
        if self._closed:
            raise MediaError("This VideoReader is closed")
        if isinstance(index, bool) or not isinstance(index, Integral):
            raise TypeError("Frame index must be a 0-based integer")
        index = int(index)
        if not 0 <= index < self.info["frame_count"]:
            raise IndexError(f"Frame index {index} outside 0..{self.info['frame_count'] - 1}")
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        if self._next <= index <= self._next + 12:
            while self._next < index:
                if not self._cap.grab():
                    raise MediaError(f"Cannot decode frame {self._next + 1} of {self.path}")
                self._next += 1
                self._check_position(self._next)
        elif index != self._next:
            if not self._cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise MediaError(f"Seeking to frame {index + 1} failed: {self.path}")
            self._next = index
            self._check_position(index)
        ok, frame = self._cap.read()
        if not ok or frame is None:
            raise MediaError(f"Cannot decode frame {index + 1} of {self.path}. No frame was repeated.")
        self._next = index + 1
        self._check_position(self._next)
        frame = _bgr(frame)
        if frame.shape[:2] != (self.info["height"], self.info["width"]):
            raise MediaError(f"Frame dimensions changed at frame {index + 1}: {self.path}")
        frame = np.ascontiguousarray(frame)
        frame.setflags(write=False)
        if frame.nbytes <= self._cache_limit:
            self._cache[index] = frame
            self._cache_bytes += frame.nbytes
            while self._cache_bytes > self._cache_limit:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= old.nbytes
        return frame

    def close(self) -> None:
        if not self._closed:
            self._cap.release()
            self._cache.clear()
            self._cache_bytes = 0
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


@dataclass
class ViewSettings:
    crop: tuple[int, int, int, int] | None = None
    scale: float = 1.0
    dx: float = 0.0
    dy: float = 0.0
    rotation: float = 0.0
    flip_x: bool = False
    flip_y: bool = False
    alpha: float = 0.55
    bf_invert: bool = False
    bf_gain: float = 1.0
    fluo_gain: float = 1.0
    overlay_mode: str = "blend"


def _bgr(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.size == 0:
        raise ValueError("Expected a non-empty uint8 decoded video frame")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 3:
        return image
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    raise ValueError("Expected a gray, BGR, or BGRA video frame")


def crop_xy(fluo: np.ndarray, rect: tuple[int, int, int, int] | None) -> np.ndarray:
    """Select x,y,width,height in full fluorescence-frame pixel coordinates."""
    fluo = _bgr(fluo)
    if rect is None:
        return fluo
    if len(rect) != 4 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in rect):
        raise ValueError("XY crop must contain four integer pixel values: x, y, width, height")
    x, y, w, h = map(int, rect)
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > fluo.shape[1] or y + h > fluo.shape[0]:
        raise ValueError(f"XY crop {tuple(rect)} lies outside fluorescence frame {fluo.shape[1]} x {fluo.shape[0]}")
    return fluo[y:y + h, x:x + w]


def registration_matrix(bf_shape: tuple, xy_shape: tuple, settings: ViewSettings) -> np.ndarray:
    """BF -> XY display affine: center/flip, rotate, isotropic fit*scale, shift.

    dx/dy are XY-canvas pixels; positive dx points right, dy points down.
    Positive rotation follows OpenCV's counter-clockwise screen convention.
    These transformed pixels must not be mistaken for original quantitative data.
    """
    bh, bw = bf_shape[:2]
    xh, xw = xy_shape[:2]
    s = settings
    if min(bh, bw, xh, xw) <= 0:
        raise ValueError("Image dimensions must be positive")
    if not all(math.isfinite(float(v)) for v in (s.scale, s.dx, s.dy, s.rotation)) or s.scale <= 0:
        raise ValueError("Scale must be positive; transform values must be finite")
    fit = min(xw / bw, xh / bh) * s.scale
    a = math.radians(s.rotation)
    rotation = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]], dtype=float)
    flip = np.diag([-1.0 if s.flip_x else 1.0, -1.0 if s.flip_y else 1.0])
    linear = fit * (rotation @ flip)
    source_center = np.array([(bw - 1) / 2, (bh - 1) / 2])
    target_center = np.array([(xw - 1) / 2 + s.dx, (xh - 1) / 2 + s.dy])
    translation = target_center - linear @ source_center
    return np.column_stack((linear, translation))


def _gain(image: np.ndarray, gain: float) -> np.ndarray:
    if not math.isfinite(float(gain)) or gain < 0:
        raise ValueError("Display gains must be finite and non-negative")
    if gain == 1.0:
        return image
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def render_views(bf: np.ndarray, fluo: np.ndarray, settings: ViewSettings) -> dict[str, np.ndarray]:
    bf = _bgr(bf)
    xy = crop_xy(fluo, settings.crop)
    if not math.isfinite(float(settings.alpha)) or not 0 <= settings.alpha <= 1:
        raise ValueError("Fluorescence alpha must be in [0,1]")
    bf_display = 255 - bf if settings.bf_invert else bf
    bf_display = _gain(bf_display, settings.bf_gain)
    xy_display = _gain(xy, settings.fluo_gain)
    affine = registration_matrix(bf.shape, xy.shape, settings)
    registered = cv2.warpAffine(bf_display, affine, (xy.shape[1], xy.shape[0]),
                                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                borderValue=(0, 0, 0))
    if settings.overlay_mode == "blend":
        overlay = cv2.addWeighted(registered, 1 - settings.alpha, xy_display, settings.alpha, 0)
    elif settings.overlay_mode == "edges":
        edges = cv2.Canny(cv2.cvtColor(registered, cv2.COLOR_BGR2GRAY), 60, 140) > 0
        overlay = xy_display.copy()
        tint = np.array([255, 255, 0], dtype=float)  # cyan BGR
        overlay[edges] = np.clip(settings.alpha * overlay[edges].astype(float) +
                                (1 - settings.alpha) * tint, 0, 255).astype(np.uint8)
    elif settings.overlay_mode == "checker":
        yy, xx = np.indices(xy.shape[:2])
        mask = ((xx // 48 + yy // 48) % 2).astype(bool)
        overlay = np.where(mask[:, :, None], xy_display, registered).astype(np.uint8)
    else:
        raise ValueError(f"Unknown overlay mode: {settings.overlay_mode}")
    return {"bf": registered, "fluo": xy_display, "overlay": overlay}


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=_json_default,
                               allow_nan=False), encoding="utf-8")


def _pad_even(image: np.ndarray) -> np.ndarray:
    h, w = image.shape[:2]
    if w % 2 or h % 2:
        return cv2.copyMakeBorder(image, 0, h % 2, 0, w % 2, cv2.BORDER_CONSTANT,
                                  value=(0, 0, 0))
    return np.ascontiguousarray(image)


def _mapping_copy(rows: list[dict]) -> tuple[list[dict], list[int]]:
    if not rows:
        raise ValueError("The mapping is empty")
    copied = []
    valid_positions = []
    previous_fluo = -1
    previous_bf = -1
    for row_index, source in enumerate(rows):
        row = dict(source)
        fi = row.get("fluo_index0")
        if isinstance(fi, bool) or not isinstance(fi, Integral) or fi <= previous_fluo:
            raise ValueError("Mapping must have strictly increasing integer fluo_index0 values")
        previous_fluo = int(fi)
        # Accept actual booleans/numpy booleans, not truthy strings such as 'False'.
        is_valid = row.get("valid", False)
        if not isinstance(is_valid, (bool, np.bool_)):
            raise ValueError("Mapping valid field must be boolean")
        if is_valid:
            bi = row.get("bf_index0")
            if isinstance(bi, bool) or not isinstance(bi, Integral) or bi < 0 or bi < previous_bf:
                raise ValueError("Mapped BF indices must be non-negative non-decreasing integers")
            if valid_positions and int(fi) != int(copied[valid_positions[-1]]["fluo_index0"]) + 1:
                raise ValueError("Valid fluorescence export frames must form one contiguous range")
            previous_bf = int(bi)
            valid_positions.append(row_index)
        row["output_index0"] = ""
        row["output_frame1"] = ""
        row["export_status"] = "pending" if is_valid else "outside_mapping"
        copied.append(row)
    if not valid_positions:
        raise ValueError("No valid mapped frames are available for export")
    return copied, valid_positions


def _write_map(path: Path, rows: list[dict]) -> None:
    priority = ["output_index0", "output_frame1", "fluo_index0", "fluo_frame1", "bf_index0",
                "bf_frame1", "target_bf_relative_s", "selected_bf_relative_s",
                "selection_error_s", "valid", "export_status"]
    fieldnames = priority + sorted({str(k) for row in rows for k in row} - set(priority))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def export_bundle(
    bf_path: str | Path, fluo_path: str | Path, outdir: str | Path,
    mapping_rows: list[dict], settings: ViewSettings, playback_fps: float = 20.0,
    make_videos: bool = True, codec: str = "MJPG",
    progress: Callable[[int, int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
    session: dict | None = None,
) -> dict:
    """Export a new directory, never edit a source or silently overwrite output.

    One nearest BF source frame per valid fluorescence frame. No temporal pixel
    interpolation. Repeated BF selections, if present in the supplied mapping,
    remain explicit in the CSV. Playback FPS is presentation speed, not inferred
    physical acquisition rate. The original BF geometry/decoded pixels are used
    in synchronized_brightfield.avi; registration/gains apply only to view videos.

    Exceptions/cancellation retain closed partial videos, a completed frame map,
    export_metadata.json and INCOMPLETE.txt. Such directories are not final data.
    """
    if not math.isfinite(float(playback_fps)) or playback_fps <= 0:
        raise ValueError("Playback FPS must be finite and positive")
    if codec not in ("MJPG", "FFV1"):
        raise ValueError("Supported export codecs are MJPG and FFV1 (AVI)")
    rows, valid_positions = _mapping_copy(mapping_rows)
    destination = Path(outdir)
    if destination.exists():
        raise FileExistsError(f"Output directory already exists; choose a new directory: {destination}")
    destination.mkdir(parents=True, exist_ok=False)
    readers: list[VideoReader] = []
    writers: dict[str, cv2.VideoWriter] = {}
    dimensions: dict[str, tuple[int, int]] = {}
    done = 0
    total = len(valid_positions)
    metadata = {
        "format": "SyncStudio export v1", "complete": False, "make_videos": bool(make_videos),
        "source_brightfield": str(bf_path), "source_fluorescence": str(fluo_path),
        "playback_fps": float(playback_fps),
        "playback_fps_is_acquisition_rate": False,
        "time_selection": "nearest existing BF frame; no temporal image interpolation",
        "spatial_settings": asdict(settings), "codec": codec if make_videos else None,
        "planned_frames": total, "written_frames": 0,
        "padding": "At most one black column/row on right/bottom to make even video dimensions",
        "native_bf": "Original decoded BF pixels and spatial coordinates; no display gain or registration",
        "derived_views": "Constant display gains and affine BF registration; not raw quantitative images",
    }
    try:
        (destination / "INCOMPLETE.txt").write_text(
            "EXPORT IN PROGRESS / NOT YET VERIFIED\n"
            "Do not use this directory as final data while this marker exists.\n"
            "If the application has stopped, inspect export_metadata.json and frame_map.csv.\n",
            encoding="utf-8")
        _write_json(destination / "session.json", session if session is not None else {
            "source_brightfield": str(bf_path), "source_fluorescence": str(fluo_path),
            "view_settings": asdict(settings),
        })
        _write_map(destination / "frame_map.csv", rows)
        _write_json(destination / "export_metadata.json", metadata)
        if make_videos:
            bf_reader = VideoReader(bf_path, cache_mb=16)
            readers.append(bf_reader)
            fluo_reader = VideoReader(fluo_path, cache_mb=16)
            readers.append(fluo_reader)
            metadata["source_brightfield_info"] = bf_reader.info
            metadata["source_fluorescence_info"] = fluo_reader.info
            for pos in valid_positions:
                row = rows[pos]
                if not 0 <= int(row["bf_index0"]) < bf_reader.info["frame_count"]:
                    raise ValueError("Mapped BF index exceeds the source video")
                if not 0 <= int(row["fluo_index0"]) < fluo_reader.info["frame_count"]:
                    raise ValueError("Mapped fluorescence index exceeds the source video")
        if progress:
            progress(0, total)
        for pos in valid_positions:
            if cancelled and cancelled():
                raise ExportCancelled(f"Export cancelled after {done}/{total} frames")
            row = rows[pos]
            if make_videos:
                bf = bf_reader.read(int(row["bf_index0"]))
                fluo = fluo_reader.read(int(row["fluo_index0"]))
                views = render_views(bf, fluo, settings)
                frames = {
                    "synchronized_brightfield.avi": _pad_even(bf),
                    "fluorescence_xy.avi": _pad_even(crop_xy(fluo, settings.crop)),
                    "overlay.avi": _pad_even(views["overlay"]),
                    "side_by_side.avi": _pad_even(np.concatenate((views["bf"], views["fluo"]), axis=1)),
                }
                for name, frame in frames.items():
                    if name not in writers:
                        size = (frame.shape[1], frame.shape[0])
                        writer = cv2.VideoWriter(str(destination / name), cv2.VideoWriter_fourcc(*codec),
                                                 float(playback_fps), size, True)
                        if not writer.isOpened():
                            writer.release()
                            raise MediaError(f"Cannot create {codec} video: {destination / name}")
                        writers[name] = writer
                        dimensions[name] = size
                    if frame.shape[1::-1] != dimensions[name]:
                        raise MediaError(f"Output dimensions changed for {name}")
                    writers[name].write(frame)
            row["output_index0"] = done
            row["output_frame1"] = done + 1
            row["export_status"] = "written" if make_videos else "mapped_only"
            done += 1
            if progress:
                progress(done, total)
        for writer in writers.values():
            writer.release()
        writers.clear()
        for name, expected_dimensions in dimensions.items():
            with VideoReader(destination / name, cache_mb=0) as checker:
                if checker.info["frame_count"] != total:
                    raise MediaError(f"Output frame count verification failed for {name}: "
                                     f"{checker.info['frame_count']} != {total}")
                if (checker.info["width"], checker.info["height"]) != expected_dimensions:
                    raise MediaError(f"Output dimension verification failed for {name}")
                checker.read(0)
                checker.read(total - 1)
        metadata.update({"complete": True, "written_frames": done,
                         "output_dimensions": dimensions,
                         "first_exported_fluo_frame1": int(rows[valid_positions[0]]["fluo_index0"]) + 1,
                         "last_exported_fluo_frame1": int(rows[valid_positions[-1]]["fluo_index0"]) + 1})
        _write_map(destination / "frame_map.csv", rows)
        _write_json(destination / "export_metadata.json", metadata)
        notes = (
            "SyncStudio synchronized export\n\n"
            "One existing brightfield frame was selected for every mapped fluorescence frame.\n"
            "frame_map.csv is authoritative for source indices and timing. UI/source frame1 is 1-based; index0 is 0-based.\n"
            "Playback FPS is presentation speed only, NOT an independently verified acquisition rate.\n"
            "Original input videos were not modified. No new intermediate temporal images were synthesized.\n"
            "synchronized_brightfield.avi: native BF geometry and decoded pixels; no display gain/registration.\n"
            "fluorescence_xy.avi: cropped decoded XY pixels; no display gain.\n"
            "overlay.avi / side_by_side.avi: display gains and spatial transformation applied, for visual review.\n"
            "side_by_side.avi: registered brightfield on left, fluorescence XY on right.\n"
            "Odd video dimensions are padded by at most one black column/row (right/bottom), never stretched.\n"
            "MJPG is lossy; FFV1 is lossless relative to already decoded source video, not to raw microscopy.\n"
            "These rendered videos are NOT raw fluorescence measurements.\n"
        )
        if not make_videos:
            notes += "\nCSV-only export: output_index0/frame1 specify the planned sequence, not existing videos.\n"
        (destination / "README_EXPORT.txt").write_text(notes, encoding="utf-8-sig")
        (destination / "INCOMPLETE.txt").unlink()
        return {"outdir": str(destination), "frames": done, "complete": True,
                "files": [p.name for p in destination.iterdir() if p.is_file()], "metadata": metadata}
    except BaseException as exc:
        for writer in writers.values():
            writer.release()
        writers.clear()
        for row in rows:
            if row["export_status"] == "pending":
                row["export_status"] = "cancelled_unwritten" if isinstance(exc, ExportCancelled) else "failed_unwritten"
        metadata.update({"complete": False, "written_frames": done, "error": str(exc)})
        try:
            _write_map(destination / "frame_map.csv", rows)
            _write_json(destination / "export_metadata.json", metadata)
            (destination / "INCOMPLETE.txt").write_text(
                "INCOMPLETE EXPORT - DO NOT USE AS FINAL DATA\n" + str(exc) +
                f"\nCompleted frame groups: {done}/{total}. Individual partial files may differ.\n"
                "A new output folder is required for retry. Source videos were not changed.\n", encoding="utf-8")
        except (OSError, ValueError, TypeError):
            pass  # Disk-full/permission failures must not hide the original exception.
        raise
    finally:
        for writer in writers.values():
            writer.release()
        for reader in readers:
            reader.close()
