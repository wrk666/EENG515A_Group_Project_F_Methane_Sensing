"""Plot the EMGR weight sweep as vector PDFs and 600 dpi PNGs.

Install matplotlib and numpy, then run python plot_emgr_sweep.py.
By default, the input CSV and output figures are beside this script.
"""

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

    keys = ("bp", "cp", "samples", "seed")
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
    return levels, data.mean(axis=3)


def save(fig, pdf, directory, name):
    pdf.savefig(fig)
    fig.savefig(directory / f"{name}.png", dpi=600)
    plt.close(fig)


def plot_weight_grid(bp, cp, samples, mean, checkpoint, directory, pdf):
    checkpoint_index = samples.index(checkpoint)
    panels = (
        (mean[:, :, checkpoint_index, 0], "(a) Leak location", "Mean error (m)"),
        (mean[:, :, checkpoint_index, 1], "(b) Methane release rate", "Mean error (%)"),
    )
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 5.6), layout="constrained")
    fig.suptitle(f"{checkpoint:,} methane readings")
    for metric, (ax, (values, title, units)) in enumerate(zip(axes, panels)):
        heat = ax.imshow(values, cmap="viridis_r", aspect="auto",
                         vmin=0, vmax=max(1, mean[..., metric].max()))
        for row, column in np.ndindex(values.shape):
            value = values[row, column]
            red, green, blue, _ = heat.cmap(heat.norm(value))
            luminance = 0.299 * red + 0.587 * green + 0.114 * blue
            best = np.isclose(value, values.min(), rtol=0, atol=1e-9)
            ax.text(column, row, f"{value:.2f}", ha="center", va="center",
                    color="black" if luminance > 0.55 else "white",
                    fontweight="bold" if best else "normal")
        ax.set_xticks(range(len(cp)), [f"{value:g}" for value in cp])
        ax.set_yticks(range(len(bp)), [f"{value:g}" for value in bp])
        ax.set(xlabel=r"$c_p$", ylabel=r"$b_p$", title=title)
        fig.colorbar(heat, ax=ax, label=units, shrink=0.9)
    save(fig, pdf, directory, f"emgr_weight_grid_{checkpoint}")


def plot_checkpoints(bp, cp, samples, mean, selected_bp, directory, pdf):
    bp_index = bp.index(selected_bp)
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.9), sharex=True, layout="constrained")
    styles = ("o-", "s--", "^:", "D-.")
    colors = ("#222222", "#0072B2", "#D55E00", "#009E73")
    for metric, ax in enumerate(axes):
        for index, weight in enumerate(cp):
            ax.plot(samples, mean[bp_index, index, :, metric],
                    styles[index % len(styles)], color=colors[index % len(colors)],
                    label=fr"$c_p={weight:g}$", markersize=3)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(0, max(1, mean[..., metric].max()) * 1.05)
    axes[0].set(title=fr"(a) Location estimate, $b_p={selected_bp:g}$", ylabel="Mean error (m)")
    axes[1].set(title="(b) Release-rate estimate", ylabel="Mean error (%)", xlabel="Methane readings")
    axes[0].legend(ncol=2, frameon=False, loc="upper right")
    axes[1].set_xticks(samples, [f"{int(value):,}" for value in samples])
    save(fig, pdf, directory, f"emgr_errors_bp_{selected_bp:g}")


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=directory / "emgr_bp_cp_sweep.csv")
    parser.add_argument("--output-dir", type=Path, default=directory / "figures")
    args = parser.parse_args()

    (bp, cp, samples, seeds), mean = load_sweep(args.csv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    with PdfPages(args.output_dir / "emgr_weight_grids_all_checkpoints.pdf") as pdf:
        for checkpoint in samples:
            plot_weight_grid(bp, cp, samples, mean, int(checkpoint), args.output_dir, pdf)

    with PdfPages(args.output_dir / "emgr_errors_all_bp.pdf") as pdf:
        for weight in bp:
            plot_checkpoints(bp, cp, samples, mean, weight, args.output_dir, pdf)
    print(f"Saved figures in {args.output_dir} (means across {len(seeds)} seeds).")


if __name__ == "__main__":
    main()
