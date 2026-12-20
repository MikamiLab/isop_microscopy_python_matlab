r"""Generate small, deterministic videos with a known temporal correspondence.

No research images are used. Run with the studio's Python environment:
    .venv\Scripts\python.exe create_demo.py

The fluorescence file deliberately has a playback FPS different from its
physical sampling interval. Its XY ROI is (x=0, y=0, width=480, height=320).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np


BF_WIDTH, BF_HEIGHT = 480, 320
BF_FPS, BF_FRAMES = 80.0, 480
FL_PLAYBACK_FPS, FL_FRAMES = 20.0, 50
FL_FIRST_BF_INDEX, FL_BF_STEP = 80, 6
LOG_START_SECONDS = 50000.0


def body_geometry(index: int):
    t = index / BF_FPS
    center = np.array([230 + 52 * math.sin(1.2 * t), 157 + 23 * math.cos(1.6 * t)])
    angle = 16 * math.sin(0.9 * t)
    rad = math.radians(angle)
    rotation = np.array([[math.cos(rad), -math.sin(rad)], [math.sin(rad), math.cos(rad)]])
    legs = []
    for x in (-49, -15, 20, 54):
        phase = 5.5 * t + x * 0.04
        for side in (-1, 1):
            root = center + rotation @ np.array([x, side * 29])
            tip = center + rotation @ np.array([x + 11 * math.sin(phase), side * (48 + 8 * math.cos(phase))])
            legs.append((tuple(np.rint(root).astype(int)), tuple(np.rint(tip).astype(int))))
    dots = [center + rotation @ np.array([x, 8 * math.sin(2.8 * t + x * 0.06)]) for x in (-48, -16, 16, 48)]
    return tuple(np.rint(center).astype(int)), angle, legs, dots


def render_bf(index: int, background: np.ndarray) -> np.ndarray:
    frame = background.copy()
    center, angle, legs, dots = body_geometry(index)
    for p, q in legs:
        cv2.line(frame, p, q, (75, 75, 75), 9, cv2.LINE_AA)
        cv2.circle(frame, q, 5, (60, 60, 60), -1, cv2.LINE_AA)
    cv2.ellipse(frame, center, (83, 36), angle, 0, 360, (131, 131, 131), -1, cv2.LINE_AA)
    cv2.ellipse(frame, center, (83, 36), angle, 0, 360, (60, 60, 60), 2, cv2.LINE_AA)
    for pt in dots:
        cv2.circle(frame, tuple(np.rint(pt).astype(int)), 6, (78, 78, 78), -1, cv2.LINE_AA)
    cv2.putText(frame, f"SYNTHETIC BF | frame {index + 1}", (8, 307), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (35, 35, 35), 1, cv2.LINE_AA)
    return frame


def render_fl(index: int, fl_index: int) -> np.ndarray:
    xy = np.zeros((BF_HEIGHT, BF_WIDTH, 3), dtype=np.uint8)
    center, angle, legs, dots = body_geometry(index)
    for p, q in legs:
        cv2.line(xy, p, q, (70, 190, 60), 5, cv2.LINE_AA)
    cv2.ellipse(xy, center, (83, 36), angle, 0, 360, (45, 15, 110), 2, cv2.LINE_AA)
    for k, pt in enumerate(dots):
        color = (80, 220, 110) if k % 2 == 0 else (190, 35, 230)
        cv2.circle(xy, tuple(np.rint(pt).astype(int)), 6, color, -1, cv2.LINE_AA)
    canvas = np.zeros((480, 640, 3), dtype=np.uint8)
    canvas[:320, :480] = xy
    # Synthetic orthogonal views are deliberately separate from the XY ROI.
    xz = np.zeros((140, 480, 3), dtype=np.uint8)
    yz = np.zeros((320, 140, 3), dtype=np.uint8)
    cv2.ellipse(xz, (center[0], 74), (80, 14), 0, 0, 360, (55, 120, 190), 2, cv2.LINE_AA)
    cv2.ellipse(yz, (70, center[1]), (15, 36), 0, 0, 360, (55, 120, 190), 2, cv2.LINE_AA)
    canvas[340:480, :480] = xz
    canvas[:320, 500:640] = yz
    for text, point in [("XY", (8, 21)), ("XZ", (8, 361)), ("YZ", (508, 21))]:
        cv2.putText(canvas, text, point, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (210, 210, 210), 1, cv2.LINE_AA)
    cv2.putText(canvas, f"SYNTHETIC | FL frame {fl_index + 1}", (8, 332), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return canvas


def video_writer(path: Path, fps: float, size: tuple[int, int]):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open the MJPG AVI writer: {path}")
    return writer


def generate(output: Path, overwrite: bool = False) -> dict[str, Path]:
    paths = {
        "brightfield": output / "demo_brightfield.avi",
        "fluorescence": output / "demo_threeview.avi",
        "log": output / "demo_brightfield_log.csv",
        "project": output / "demo_project.json",
        "fluo_times": output / "demo_fluorescence_times.csv",
    }
    existing = [p for p in paths.values() if p.exists()]
    if existing and not overwrite:
        raise FileExistsError("Demo output already exists. Choose a new --output-dir, or explicitly use --overwrite-generated.\n" + "\n".join(map(str, existing)))
    output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261214)
    gradient = np.linspace(-7, 7, BF_WIDTH)[None, :]
    gray = np.clip(179 + gradient + rng.normal(0, 1.2, (BF_HEIGHT, BF_WIDTH)), 0, 255).astype(np.uint8)
    background = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    writer = video_writer(paths["brightfield"], BF_FPS, (BF_WIDTH, BF_HEIGHT))
    try:
        for index in range(BF_FRAMES):
            writer.write(render_bf(index, background))
    finally:
        writer.release()
    writer = video_writer(paths["fluorescence"], FL_PLAYBACK_FPS, (640, 480))
    try:
        for fl_index in range(FL_FRAMES):
            writer.write(render_fl(FL_FIRST_BF_INDEX + FL_BF_STEP * fl_index, fl_index))
    finally:
        writer.release()
    with paths["log"].open("w", encoding="utf-8", newline="") as stream:
        csv_writer = csv.writer(stream)
        csv_writer.writerow(["frame", "timestamp"])
        for index in range(BF_FRAMES):
            csv_writer.writerow([index + 1, f"{LOG_START_SECONDS + index / BF_FPS:.6f}"])
    with paths["fluo_times"].open("w",encoding="utf-8",newline="") as stream:
        w=csv.writer(stream);w.writerow(["frame","timestamp"]);w.writerows((i+1,i*0.075) for i in range(FL_FRAMES))
    project = {
        "schema_version": 1,
        "app_version": "2.0.0",
        "index_convention": "UI and frame1 columns are 1-based; anchors and index0 are 0-based",
        "paths": {"bf": paths["brightfield"].name, "fluo": paths["fluorescence"].name, "log": paths["log"].name},
        "source_fingerprints": {},
        "view": {"crop": [0, 0, 480, 320], "scale": 1.0, "dx": 0.0, "dy": 0.0,
                 "rotation": 0.0, "flip_x": False, "flip_y": False, "alpha": 0.55,
                 "bf_gain": 1.0, "fluo_gain": 1.0, "bf_invert": False, "overlay_mode": "blend"},
        "anchors": [{"fluo_frame": 0, "bf_frame": 80, "note": "Known synthetic start"},
                    {"fluo_frame": 49, "bf_frame": 374, "note": "Known synthetic end"}],
        "model": "affine",
        "timing": {"bf_clock_source": "log", "first_log_frame_id": None,
                   "manual_bf_fps": 80.0, "fluo_dt_s": 0, "fluo_timestamps_path": paths["fluo_times"].name,
                   "bf_time_axis_applied": True, "fluo_time_axis_applied": True},
        "trim_bf_frame1": [81, 375],
        "verification": {"log": False, "crop": False, "sync": False},
        "ui": {"bf_frame1": 81, "fluo_frame1": 1, "linked": True, "play_fps": 10.0},
        "export": {"playback_fps": 20.0, "codec": "MJPG"},
        "limitations": ["Synthetic demonstration only; not biological evidence.",
                        "Known FL sampling interval is 0.075 s; AVI playback is 20 fps.",
                        "Review all three verification checkboxes before export."],
    }
    paths["project"].write_text(json.dumps(project, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return paths


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "demo")
    parser.add_argument("--overwrite-generated", action="store_true", help="Replace only this generator's five named demo files in the selected directory.")
    args = parser.parse_args()
    try:
        paths = generate(args.output_dir, args.overwrite_generated)
    except Exception as exc:
        print(f"ERROR: {exc}")
        return 1
    for name, path in paths.items():
        print(f"{name}: {path.resolve()}")
    print("XY ROI: x=0, y=0, width=480, height=320")
    print("Known correspondence (1-based): BF frame = 81 + 6 * (FL frame - 1)")
    print("Example anchors: FL 1 <-> BF 81; FL 25 <-> BF 225; FL 50 <-> BF 375")
    print("BF sampling: 80 Hz. FL physical interval: 0.075 s (13.333... Hz).")
    print("FL AVI playback: 20 fps. Playback FPS is deliberately NOT acquisition FPS.")
    print("This demo is synthetic and is not biological evidence.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
