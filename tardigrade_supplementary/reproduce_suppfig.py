"""Reproduce Supplementary Fig. 10 time-series plots and descriptive correlations."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parent


def read_table(path, columns):
    groups = {}
    with path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row["muscle_id"], []).append([float(row[c]) for c in columns])
    return {key: np.asarray(values, dtype=float) for key, values in groups.items()}


def load_data(root=ROOT):
    root = Path(root)
    cfg = json.loads((root / "analysis_settings.json").read_text(encoding="utf-8"))
    data = read_table(root / "data/muscle_timeseries.csv", [
        "volume_index", "time_s", "length_um", "mcherry_mean_au", "gcamp6s_mean_au", "ratio"])
    endpoints = read_table(root / "data/endpoint_measurements.csv", [
        "volume_index", "distal_z_vox", "distal_y_vox", "distal_x_vox",
        "proximal_z_vox", "proximal_y_vox", "proximal_x_vox",
        "distal_mcherry_mean_raw", "distal_gcamp6s_mean_raw"])
    return cfg, data, endpoints


def validate(cfg, data, endpoints, root=ROOT):
    """Validate row counts, frame order, timestamps, ratio, lengths and correlations."""
    root = Path(root)
    specs = cfg["datasets"]
    figure_number = str(cfg["figure_number"])
    if cfg["figure"] != f"Supplementary Fig. {figure_number}d–f":
        raise ValueError("Inconsistent figure number in settings")
    with (root / "manifest.csv").open(encoding="utf-8", newline="") as handle:
        manifest = list(csv.DictReader(handle))
    if len(manifest) != 6 or len(specs) != 6:
        raise ValueError("Expected six records in settings and manifest")
    with (root / "identifier_history.csv").open(encoding="utf-8", newline="") as handle:
        history = list(csv.DictReader(handle))
    if len(history) != 6 or len({h["old_muscle_id"] for h in history}) != 6:
        raise ValueError("Invalid identifier history")
    for spec, row, h in zip(specs, manifest, history):
        pos = spec["position"]
        leg = spec["leg"]
        ident = "T%d_%s%s_seg%d" % (spec["animal"], leg, "_" + pos if pos else "", spec["segment"])
        suffix = (" (" + pos + ")" if pos else "") + (", 1st segment" if spec["segment"]==1 else ", 2nd segment")
        historical_label = leg + suffix
        label = spec["display_leg"] + suffix
        if not (ident == spec["id"] == row["muscle_id"] == h["new_muscle_id"]
                and historical_label == h["new_label"]
                and label == spec["label"] == row["muscle_label"] == h["current_display_label"]
                and row["animal_id"] == "T" + str(spec["animal"])
                and row["panel"] == h["current_figure_panel"] == figure_number + spec["panel"]
                and row["muscle_id"] in data
                and all(row[k] == str(spec[k]) for k in ("position", "leg", "display_leg", "segment", "source_sheet", "source_range", "n_volumes", "reused_fig3c"))):
            raise ValueError("Manifest mismatch for " + ident)
    assert set(data) == {s["id"] for s in specs}
    assert set(endpoints) == {s["id"] for s in specs if not s["reused_fig3c"]}
    summary = []
    for s in specs:
        key = s["id"]
        a = data[key]
        n = s["n_volumes"]
        assert a.shape == (n, 6) and np.isfinite(a).all(), key
        np.testing.assert_array_equal(a[:, 0], np.arange(n), err_msg=key)
        assert a[0, 1] == 0 and np.all(np.diff(a[:, 1]) > 0), key
        np.testing.assert_allclose(a[-1, 1], s["last_time_s"], rtol=0, atol=1e-10)
        assert np.all(a[:, 2] >= 0) and np.all(a[:, 3] > 0), key
        ratio = a[:, 4] / a[:, 3]  # both means are already offset-corrected
        np.testing.assert_allclose(ratio, a[:, 5], rtol=1e-12, atol=1e-12, err_msg=key)
        r = float(np.corrcoef(a[:, 2], ratio)[0, 1])
        np.testing.assert_allclose(r, s["expected_pearson_r"], rtol=0, atol=1e-12, err_msg=key)
        if not s["reused_fig3c"]:
            e = endpoints[key]
            assert e.shape == (n, 9) and np.isfinite(e).all(), key
            np.testing.assert_array_equal(e[:, 0], a[:, 0], err_msg=key)
            length = np.linalg.norm(e[:, 1:4] - e[:, 4:7], axis=1) * cfg["voxel_size_um"]
            # T2 L-4's original intermediate CSV stored rounded centroids/lengths.
            np.testing.assert_allclose(length, a[:, 2], rtol=0, atol=2e-6, err_msg=key)
            np.testing.assert_allclose(e[:, 7:9] - cfg["fluorescence_offset_counts"],
                                       a[:, 3:5], rtol=0, atol=1e-10, err_msg=key)
        if s["animal"] in (2, 3):
            values = np.loadtxt(root / f'data/T{s["animal"]}_camera_ch1_timestamps.txt').ravel()
            h = cfg["camera_timestamp_header_values"]
            k = cfg["camera_frames_per_volume"]
            assert len(values) == h + n*k and values[0] == k and np.isfinite(values).all()
            assert np.all(np.diff(values[h:]) > 0)
            elapsed = (values[h::k] - values[h]) / 1e6
            np.testing.assert_allclose(elapsed, a[:, 1], rtol=0, atol=1e-10, err_msg=key)
        summary.append({"panel": figure_number + s["panel"], "muscle_label": s["label"], "muscle_id": key, "n_timepoints": n,
                        "pearson_r": r, "reused_fig3c": s["reused_fig3c"]})
    for i in range(0, len(specs), 2):
        np.testing.assert_array_equal(data[specs[i]["id"]][:, 1], data[specs[i+1]["id"]][:, 1])
    return summary


def plot_timeseries(cfg, data):
    """Three animal rows, each with two columns of three traces (panels d–f)."""
    specs = cfg["datasets"]
    color = cfg["colors"]
    fig = plt.figure(figsize=(7.09, 10.0))
    outer = fig.add_gridspec(3, 2, left=0.15, right=0.98, top=0.93, bottom=0.06,
                             hspace=0.52, wspace=0.25)
    for i, spec in enumerate(specs):
        a = data[spec["id"]]
        gs = outer[i//2, i%2].subgridspec(3, 1, hspace=0.26)
        ax = [fig.add_subplot(gs[0])]
        ax.extend(fig.add_subplot(gs[j], sharex=ax[0]) for j in (1, 2))
        t = a[:, 1]
        ax[0].plot(t, a[:, 2], color=color["length"], lw=0.8)
        ax[1].plot(t, a[:, 4], color=color["gcamp6s"], lw=0.8, label="GCaMP6s")
        ax[1].plot(t, a[:, 3], color=color["mcherry"], lw=0.8, label="mCherry")
        ax[2].plot(t, a[:, 5], color=color["ratio"], lw=0.8)
        ax[0].set_title(spec["label"], fontsize=9, pad=4)
        if i % 2 == 0:
            fig.text(0.035, ax[0].get_position().y1 + 0.028, f'{cfg["figure_number"]}{spec["panel"]}  Tardigrade {spec["animal"]} (T{spec["animal"]})',
                     fontweight="bold", fontsize=10, va="bottom")
        for j, (axis, name, label) in enumerate(zip(ax, ["length", "fluorescence", "ratio"],
                                      ["Muscle length\n(µm)", "Fluorescence\n(a.u.)", "Ratio"])):
            lim = spec["y_axes"][name]
            axis.set_xlim(t[0], t[-1]); axis.set_ylim(lim["min"], lim["max"])
            axis.xaxis.set_major_locator(MultipleLocator(10))
            axis.yaxis.set_major_locator(MultipleLocator(lim["tick"]))
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(labelsize=7, length=2.5, width=0.6, pad=2)
            axis.spines[["bottom", "left"]].set_linewidth(0.6)
            if i % 2 == 0: axis.set_ylabel(label, fontsize=7, labelpad=3)
            if j < 2: axis.tick_params(labelbottom=False)
            else: axis.set_xlabel("Time (s)", fontsize=8, labelpad=2)
        if i == 0: ax[1].legend(loc="upper right", fontsize=6, frameon=False, ncol=2, handlelength=1.0)
    return fig


def main():
    if not __debug__:
        raise RuntimeError("Run without the Python -O flag to enable verification.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-only", action="store_true", help="Check data without plotting")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "output")
    args = parser.parse_args()
    cfg, data, endpoints = load_data()
    summary = validate(cfg, data, endpoints)
    for row in summary:
        print(f'{row["muscle_id"]:18s}  n={row["n_timepoints"]:3d}  r={row["pearson_r"]:+.9f}')
    print("PASS: all six time series; five endpoint datasets; T2/T3 timestamps.")
    if not args.validate_only:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with (args.output_dir / "correlations.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
            writer.writeheader(); writer.writerows(summary)
        fig = plot_timeseries(cfg, data)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(args.output_dir / f'SuppFig{cfg["figure_number"]}d_f_timeseries.{ext}', dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
