from tqdm import tqdm

"""
Sigma-bisection core for script-synthetic/Calibrate-Severity.py: finds the
corruption severity sigma that aligns a synthetic AP50 with a real target AP50.
"""


def calibrate_sigma(measure_ap50, sigma_min, sigma_max, ap50_real, tol, max_iter):
    """
    Bisection search for the sigma that makes measure_ap50(sigma) == ap50_real,
    assuming measure_ap50 is (approximately) monotonically decreasing in sigma:
    stronger corruption -> lower synthetic AP50.

    Handles non-convergence explicitly (does not fail silently): if even the
    weakest corruption is already too strong, or even the strongest corruption is
    not strong enough, the closest sigma reached and the residual gap are reported
    with converged=False.

    :return: dict with sigma_star, ap50_synth_achieved, gap, converged, note, iterations
    """
    iterations = []
    pbar = tqdm(total=max_iter + 2, desc="Sigma bisection", unit="eval")

    def record(sigma):
        ap50_synth = measure_ap50(sigma)
        iterations.append({"sigma": sigma, "ap50_synth": ap50_synth})
        pbar.set_postfix({"sigma": "{:.4f}".format(sigma), "AP50_synth": "{:.4f}".format(ap50_synth),
                          "gap": "{:+.4f}".format(ap50_synth - ap50_real)})
        pbar.update(1)
        return ap50_synth

    try:
        ap50_at_min = record(sigma_min)
        if ap50_at_min < ap50_real:
            return {"sigma_star": sigma_min, "ap50_synth_achieved": ap50_at_min, "gap": ap50_at_min - ap50_real,
                    "converged": False, "iterations": iterations,
                    "note": "AP50_synth at sigma_min ({:.4f}) is already below AP50_real ({:.4f}); the corruption "
                            "range does not bracket the target from below.".format(ap50_at_min, ap50_real)}

        ap50_at_max = record(sigma_max)
        if ap50_at_max > ap50_real:
            return {"sigma_star": sigma_max, "ap50_synth_achieved": ap50_at_max, "gap": ap50_at_max - ap50_real,
                    "converged": False, "iterations": iterations,
                    "note": "AP50_synth at sigma_max ({:.4f}) is still above AP50_real ({:.4f}); the corruption "
                            "cannot reach the target severity within range.".format(ap50_at_max, ap50_real)}

        lo, hi = sigma_min, sigma_max
        best_sigma, best_ap50, best_gap = sigma_min, ap50_at_min, abs(ap50_at_min - ap50_real)

        for _ in range(max_iter):
            mid = (lo + hi) / 2.0
            ap50_mid = record(mid)
            gap = ap50_mid - ap50_real

            if abs(gap) < best_gap:
                best_sigma, best_ap50, best_gap = mid, ap50_mid, abs(gap)

            if abs(gap) < tol:
                return {"sigma_star": mid, "ap50_synth_achieved": ap50_mid, "gap": gap,
                        "converged": True, "note": None, "iterations": iterations}

            if ap50_mid > ap50_real:
                lo = mid  # corruption too weak -> strengthen
            else:
                hi = mid  # corruption too strong -> weaken

        return {"sigma_star": best_sigma, "ap50_synth_achieved": best_ap50, "gap": best_ap50 - ap50_real,
                "converged": False, "iterations": iterations,
                "note": "max_iter ({}) reached without meeting tolerance ({}); reporting the closest sigma "
                        "found.".format(max_iter, tol)}
    finally:
        pbar.close()
