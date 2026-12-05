"""Sweep the three EMGR scoring weights with matched noise seeds."""

import csv
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
from Ruikun_Sensing.EmgrEstimator import EmgrEstimator


SEEDS = range(4)
AP_VALUES = (0.5, 1.0, 2.0)
BP_VALUES = (1e-5, 1e-4, 1e-3, 0.1)
CP_VALUES = (0.0, 0.25, 0.5, 1.0, 2.0)
CHECKPOINTS = (300, 600, 900, 1200, 1600, main.N_STEPS)


def sweep():
    output_path = Path(__file__).with_name("emgr_ap_bp_cp_sweep.csv")
    total = len(SEEDS) * len(AP_VALUES) * len(BP_VALUES) * len(CP_VALUES)

    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow([
            "seed", "ap", "bp", "cp", "samples",
            "location_error_m", "emission_rate_error_pct",
        ])

        settings_grid = product(SEEDS, AP_VALUES, BP_VALUES, CP_VALUES)
        for count, (seed, ap, bp, cp) in enumerate(settings_grid, start=1):
            print(f"[{count}/{total}] seed={seed}, ap={ap:g}, bp={bp:g}, cp={cp:g}",
                  flush=True)

            def make_estimator(srm, **settings):
                settings.update(ap=ap, bp=bp, cp=cp)
                return EmgrEstimator(srm, **settings)

            with patch.object(main, "EmgrEstimator", make_estimator):
                _, log = main.run("emgr_anchor", seed=seed)

            for samples in CHECKPOINTS:
                index = samples - 1
                location_error = np.linalg.norm(log["loc"][index] - main.SOURCE_XY)
                emission_error_pct = 100 * abs(log["q_neigh_rel_err"][index])
                writer.writerow([
                    seed, ap, bp, cp, samples, location_error, emission_error_pct,
                ])

            output.flush()

    print(f"Saved {output_path}")


if __name__ == "__main__":
    sweep()
