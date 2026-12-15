"""Compare Gramian diagnostics and leak errors across EMGR scoring weights.

Place in Alex_IPP and run from the project root:
    python -m Alex_IPP.analyze_w
"""

import argparse
import csv
from itertools import product
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

import main as simulation


def analyze_flight(log, srm, estimator, checkpoints):
    """Replay actual samples using a fresh estimator and compute checkpoint metrics."""
    for count, (position, reading) in enumerate(
        zip(log["pos"], log["y"], strict=True), start=1
    ):
        srm.rlsUpdate(srm.getCachedSrm(position, simulation.WIND), reading)
        gradient = estimator.compute_gradient(position, simulation.WIND)
        gramian = estimator.calculate_W(gradient, update_W=True)
        if count not in checkpoints:
            continue

        largest, smallest = np.linalg.svd(gramian, compute_uv=False)
        tolerance = largest * max(gramian.shape) * np.finfo(gramian.dtype).eps
        rank = int(largest > tolerance) + int(smallest > tolerance)

        regularized = gramian + estimator.ew_ * np.eye(2)
        reg_largest, reg_smallest = np.linalg.svd(regularized, compute_uv=False)

        yield {
            "samples": count,
            "raw_sigma_max": largest,
            "raw_sigma_min": smallest,
            "raw_numerical_rank": rank,
            "raw_condition_number": largest / smallest if rank == 2 else np.inf,
            "regularized_condition_number": (
                reg_largest / reg_smallest if reg_smallest > 0 else np.inf
            ),
            "location_error_m": np.linalg.norm(log["loc"][count - 1] - simulation.SOURCE_XY),
            "emission_rate_error_pct": 100 * abs(log["q_neigh_rel_err"][count - 1]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ap", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--bp", type=float, nargs="+", default=[1e-5, 1e-4, 1e-3, 0.1])
    parser.add_argument("--cp", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0, 2.0])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--steps", type=int, default=simulation.N_STEPS)
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("w_analysis_results.csv"))
    args = parser.parse_args()
    if not 1 <= args.steps <= simulation.N_STEPS:
        parser.error(f"--steps must be between 1 and {simulation.N_STEPS}")
    if any(not np.isfinite(weight) or weight < 0 for weight in args.ap + args.bp + args.cp):
        parser.error("weights must be finite and nonnegative")
    if any(seed < 0 for seed in args.seeds):
        parser.error("seeds must be nonnegative")

    checkpoints = {step for step in (300, 600, 900, 1200, 1600) if step <= args.steps}
    checkpoints.add(args.steps)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=1, user_api="blas"):
        with args.output.open("w", newline="", encoding="utf-8") as output:
            writer = None
            for seed, ap, bp, cp in product(args.seeds, args.ap, args.bp, args.cp):
                print(f"Running seed={seed}, ap={ap:g}, bp={bp:g}, cp={cp:g}", flush=True)
                _, log = simulation.run(
                    "emgr_anchor", seed=seed, n_steps=args.steps, ap=ap, bp=bp, cp=cp
                )
                x, y = simulation.SOURCE_XY
                plume = simulation.Particle(source_pos=(x, y), params=[simulation.Q_TRUE, x, y, 0])
                _, srm, estimator = simulation.build_estimators(plume, ap=ap, bp=bp, cp=cp)

                for metrics in analyze_flight(log, srm, estimator, checkpoints):
                    row = {"seed": seed, "ap": ap, "bp": bp, "cp": cp, **metrics}
                    if writer is None:
                        writer = csv.DictWriter(output, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                output.flush()

    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
