"""Plot the three-weight EMGR sweep as vector PDFs & PNGs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def load_sweep(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        rows = list(csv.DictReader(source))

    if rows and "ap" not in rows[0]:
        for row in rows:
            row["ap"] = "1.0"  # Earlier two-weight sweeps fixed ap at 1.

    keys = ("ap", "bp", "cp", "samples", "seed")
    errors = ("location_error_m", "emission_rate_error_pct")
    levels = [sorted({float(row[key]) for row in rows}) for key in keys]
    shape = tuple(map(len, levels))
    data = np.full((*shape, 2), np.nan)
    indices = [{value: index for index, value in enumerate(level)} for level in levels]

    for row in rows:
        index = tuple(lookup[float(row[key])] for key, lookup in zip(keys, indices))
        if not np.isnan(data[index]).all():
            raise ValueError(f"Duplicate sweep row for {index}")
        data[index] = [float(row[key]) for key in errors]

    if not rows or not np.isfinite(data).all():
        raise ValueError("Expected one finite result for each weight, checkpoint, and seed.")
    return levels, data.mean(axis=4)


def save(fig, pdf, directory, name):
    pdf.savefig(fig)
    fig.savefig(directory / f"{name}.png", dpi=600)
    plt.close(fig)


METRIC_LABELS = ("Mean location error (m)", "Mean release-rate error (%)")


def plot_weight_grid(ap, bp, cp, mean, checkpoint_index, samples, directory, pdf):
    fig, axes = plt.subplots(2, len(ap), figsize=(3 * len(ap) + 0.5, 5),
                             layout="constrained", squeeze=False)
    fig.suptitle(f"{int(samples[checkpoint_index]):,} methane readings")
    for metric, label in enumerate(METRIC_LABELS):
        grid = mean[:, :, :, checkpoint_index, metric]
        best = grid.min()
        for ap_index, weight in enumerate(ap):
            ax = axes[metric, ap_index]
            values = grid[ap_index]
            heat = ax.imshow(values, cmap="viridis_r", aspect="auto",
                             vmin=0, vmax=max(1, mean[..., metric].max()))
            for row, col in np.ndindex(values.shape):
                value = values[row, col]
                red, green, blue, _ = heat.cmap(heat.norm(value))
                luminance = 0.299 * red + 0.587 * green + 0.114 * blue
                ax.text(col, row, f"{value:.2f}", ha="center", va="center",
                        color="black" if luminance > 0.55 else "white",
                        fontweight="bold" if np.isclose(value, best, rtol=0, atol=1e-9) else "normal")
            ax.set_xticks(range(len(cp)), [f"{value:g}" for value in cp])
            ax.set_yticks(range(len(bp)), [f"{value:g}" for value in bp])
            ax.set(xlabel=r"$c_p$", ylabel=r"$b_p$" if ap_index == 0 else "",
                   title=fr"$a_p={weight:g}$" if metric == 0 else "")
        fig.colorbar(heat, ax=axes[metric], label=label)
    save(fig, pdf, directory, f"emgr_weight_grid_{int(samples[checkpoint_index])}")


def plot_checkpoints(ap, bp, cp, samples, mean, bp_index, directory, pdf):
    fig, axes = plt.subplots(2, len(ap), figsize=(3.2 * len(ap), 5),
                             sharex=True, sharey="row", layout="constrained", squeeze=False)
    fig.suptitle(fr"$b_p={bp[bp_index]:g}$")
    styles = ("o-", "s--", "^:", "D-.", "v-")
    colors = ("#222222", "#0072B2", "#D55E00", "#009E73", "#CC79A7")
    for metric, label in enumerate(METRIC_LABELS):
        for ap_index, weight in enumerate(ap):
            ax = axes[metric, ap_index]
            for index, cp_weight in enumerate(cp):
                ax.plot(samples, mean[ap_index, bp_index, index, :, metric],
                        styles[index % len(styles)], color=colors[index % len(colors)],
                        label=fr"$c_p={cp_weight:g}$", markersize=3)
            ax.grid(axis="y", alpha=0.25)
            ax.set_ylim(0, max(1, mean[..., metric].max()) * 1.05)
            if ap_index == 0:
                ax.set_ylabel(label)
            if metric == 0:
                ax.set_title(fr"$a_p={weight:g}$")
            else:
                ax.set_xlabel("Methane readings")
                ax.set_xticks(samples, [f"{int(value):,}" for value in samples])
    axes[0, 0].legend(ncol=2, frameon=False)
    save(fig, pdf, directory, f"emgr_errors_bp_{bp[bp_index]:g}")


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=directory / "emgr_ap_bp_cp_sweep.csv")
    parser.add_argument("--output-dir", type=Path, default=directory / "figures_ap_bp_cp")
    args = parser.parse_args()

    (ap, bp, cp, samples, seeds), mean = load_sweep(args.csv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    with PdfPages(args.output_dir / "emgr_weight_grids_all_checkpoints.pdf") as pdf:
        for index in range(len(samples)):
            plot_weight_grid(ap, bp, cp, mean, index, samples, args.output_dir, pdf)

    with PdfPages(args.output_dir / "emgr_errors_all_bp.pdf") as pdf:
        for index in range(len(bp)):
            plot_checkpoints(ap, bp, cp, samples, mean, index, args.output_dir, pdf)

    print(f"Saved figures in {args.output_dir} (means across {len(seeds)} seeds).")


if __name__ == "__main__":
    main()
