"""Print and plot an illustrative two-move EMGR comparison."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

def main():
    ap, bp = 1.0, 1e-4
    # Illustrative regularized Gramians, one per candidate move.
    gramians = np.array([np.diag([10.0, 1.0]), np.diag([3.0, 3.0])])
    largest, smallest = np.linalg.svd(gramians, compute_uv=False).T

    determinant_term = -ap * np.log(np.linalg.det(gramians))
    weakest_term = bp / smallest
    log_condition = np.log(largest / smallest)
    baseline = determinant_term + weakest_term

    print("Move    -ap log(det)    bp / sigma_min    cp log(cond)    Total")
    for cp in (0.0, 0.25):
        print(f"cp = {cp:g}")
        balance_term = cp * log_condition
        scores = baseline + balance_term
        for i, move in enumerate(("A", "B")):
            print(f"{move:>4} {determinant_term[i]:>15.6f} {weakest_term[i]:>17.6f}"
                  f" {balance_term[i]:>15.6f} {scores[i]:>10.6f}")
        print(f"Preferred move: {('A', 'B')[scores.argmin()]}")

    weights = np.linspace(0, 0.25, 251)
    scores = baseline[:, None] + log_condition[:, None] * weights
    switch = (baseline[1] - baseline[0]) / (log_condition[0] - log_condition[1])
    print(f"Scores tie at cp = {switch:.4f}")

    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    ax.plot(weights, scores[0], color="#0072B2", label="Move A (10, 1)", linewidth=2)
    ax.plot(weights, scores[1], "--", color="#D55E00", label="Move B (3, 3)", linewidth=2)
    ax.axvline(switch, color="0.45", linestyle=":", label=f"Tie at $c_p={switch:.3f}$")
    ax.scatter(switch, baseline[1], color="0.2", zorder=3)
    ax.set(xlabel=r"Condition-number weight $c_p$", ylabel="Move score (lower is better)",
           title="When the condition-number penalty changes the preferred move")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False)
    output = Path(__file__).with_name("emgr_score_example.png")
    fig.savefig(output, dpi=300)
    print(f"Saved {output}")

if __name__ == "__main__":
    main()
