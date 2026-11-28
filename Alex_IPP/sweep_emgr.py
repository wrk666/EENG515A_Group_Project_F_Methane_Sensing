import csv
from pathlib import Path
from unittest.mock import patch

import numpy as np

import main
from Alex_IPP.EmgrEstimator2 import EmgrEstimator


if __name__ == "__main__":
    seeds = range(4)
    bp_values = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)
    cp_values = (0.0, 0.25, 0.5, 1.0)
    checkpoints = (300, 600, 900, 1200, 1600, main.N_STEPS)
    output_path = Path(__file__).with_name("emgr_bp_cp_sweep.csv")

    with output_path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output)
        writer.writerow(["seed", "bp", "cp", "samples", "location_error_m", "emission_rate_error_pct",])

        for seed in seeds:
            for bp in bp_values:
                for cp in cp_values:
                    print(f"Running seed={seed}, bp={bp:g}, cp={cp:g}", flush=True)

                    def make_estimator(srm, **settings):
                        settings.update(bp=bp, cp=cp)
                        return EmgrEstimator(srm, **settings)

                    with patch.object(main, "EmgrEstimator", make_estimator):
                        _, log = main.run("emgr_anchor", seed=seed)

                    for samples in checkpoints:
                        index = samples - 1
                        location_error = np.linalg.norm(log["loc"][index] - main.SOURCE_XY)
                        emission_error_pct = 100 * abs(log["q_neigh_rel_err"][index])
                        writer.writerow([seed, bp, cp, samples, location_error, emission_error_pct,])

                    output.flush()

    print(f"Saved {output_path}")