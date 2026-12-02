import os
import json
import multiprocessing
import time
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from net.evaluation.paired_bootstrap import (N_PAIRED_RESAMPLES, eval_set_arrays, load_eval_set, percentile_ci,
                                             resample_weights, weighted_ap50)
from net.metrics.vs.read_experiments import read_experiments
from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT

DATA_YAML_DIR = PROJECT_ROOT + "/doc/dataset-yaml"
OUTPUT_DIR = PROJECT_ROOT + "/doc/experiments-metrics"

MODELS = ("yolo11l", "yolo26l", "rtdetr-l")
SEEDS = (0, 1, 2)
CONDITIONS = ("night", "fog")

# a bound is "approximate" when the bisection points bracketing it are farther apart than this
# fraction of the sigma search range (linear interpolation over a wide gap)
APPROXIMATE_GAP_FRACTION = 0.10

N_WORKERS = min(16, os.cpu_count() or 1)

# filled in main() before the worker pool is forked (read-only in the workers)
WEIGHTS = {}


def evaluate_leg(task: tuple) -> tuple:
    """
    Worker: AP50 point estimate + bootstrap distribution of one leg (real test split or synthetic set).

    :param task: (key, leg, (path_images, path_labels, path_ignore), predictions_path, weights_name)
    :return: (key, leg, {"ap50", "ap50_boot", "n_sequences"})
    """
    key, leg, paths, predictions_path, weights_name = task
    eval_set = load_eval_set(*paths)
    arrays = eval_set_arrays(eval_set, predictions_path)
    weights = WEIGHTS[weights_name]
    if weights.shape[1] != len(eval_set["sequence_ids"]):
        raise ValueError("{}: {} sequences, weights for {}".format(weights_name, len(eval_set["sequence_ids"]),
                                                                  weights.shape[1]))
    return key, leg, {
        "ap50": weighted_ap50(arrays, np.ones(len(eval_set["sequence_ids"]))),
        "ap50_boot": np.array([weighted_ap50(arrays, w) for w in weights]),
        "n_sequences": len(eval_set["sequence_ids"]),
    }


def sigma_at(points: list, ap_target: float, sigma_range: list) -> tuple:
    """
    Invert the (monotone decreasing) AP50_synth(sigma) curve by linear interpolation between bisection points.

    :param points: sorted [(sigma, ap50_synth), ...] from calibration search.iterations
    :param ap_target: AP50 value to invert
    :param sigma_range: [sigma_min, sigma_max] of the search
    :return: (sigma, flag) with flag in {"exact", "approximate", "censored"}
             ("censored": target outside the curve, sigma clipped to the search range)
    """
    if ap_target >= points[0][1]:
        return points[0][0], "censored"
    if ap_target <= points[-1][1]:
        return points[-1][0], "censored"

    for (s0, a0), (s1, a1) in zip(points, points[1:]):
        if a0 >= ap_target >= a1:
            sigma = s0 if a0 == a1 else s0 + (a0 - ap_target) * (s1 - s0) / (a0 - a1)
            wide = (s1 - s0) > APPROXIMATE_GAP_FRACTION * (sigma_range[1] - sigma_range[0])
            return sigma, "approximate" if wide else "exact"

    raise ValueError("AP50(sigma) curve is not monotone decreasing")


def format_bound(sigma: float, flag: str) -> str:
    return "{}{:.2f}".format("≈" if flag == "approximate" else "", sigma)


def main():
    """
        | =========================== |
        |       SIGMA* INTERVAL       |
        |        Adverse Weather      |
        | =========================== |

        Indeterminacy interval of the calibrated severity sigma*: the AP50_synth(sigma) curve of the
        bisection (calibration search.iterations, linear interpolation) is inverted at the bounds of
        the sequence-bootstrap CI95 of
        (a) AP50 real                         -> [SIGMA LO (REAL), SIGMA HI (REAL)]
        (b) AP50 real - AP50 synth at sigma*  -> [SIGMA LO, SIGMA HI]   (both legs, independent resamples)
        CPU only. Output: doc/experiments-metrics/...|sigma-interval.csv, -paper.csv and .json

    """

    print("| =========================== |\n"
          "|       SIGMA* INTERVAL       |\n"
          "|        Adverse Weather      |\n"
          "| =========================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    parser = parameters()

    with open(os.path.join(DATA_YAML_DIR, "{}|split={}.yaml".format(parser.dataset, parser.split)), "r") as file:
        dataset_root = yaml.safe_load(file)["path"]

    # =========== #
    # CALIBRATION #
    # =========== #
    experiments = read_experiments()
    calibrations, tasks = {}, []
    for model in MODELS:
        for seed in SEEDS:
            matches = [e['experiment_path'] for e in experiments
                       if (lambda m: m.get('dataset') == parser.dataset and m.get('split') == parser.split and
                           m.get('seed') == str(seed) and m.get('ep') == str(parser.epochs) and
                           m.get('model') == model)(get_experiment_metadata(e['experiment_name']))]
            if len(matches) != 1:
                raise FileNotFoundError("expected 1 baseline run for {} seed={}, found {}".format(model, seed,
                                                                                                 len(matches)))
            path_experiment = matches[0]

            for condition in CONDITIONS:
                with open(os.path.join(path_experiment, "calibration", "calibration_{}.json".format(condition)),
                          "r") as file:
                    calibration = json.load(file)
                key = (model, seed, condition)
                calibrations[key] = calibration
                if not calibration["converged"]:
                    continue

                # real leg: test-<condition>
                test_split = "test-{}".format(condition)
                tasks.append((key, "real",
                              tuple(os.path.join(dataset_root, kind, test_split) for kind in ("images", "labels", "ignore")),
                              os.path.join(path_experiment, "test", test_split, "predictions_raw.json"),
                              test_split))

                # synthetic leg: daylight-ref corrupted at sigma*
                sigma_tag = "s{:.3f}".format(calibration["sigma_star"])
                synth_root = os.path.join(dataset_root, "synthetic", "{}-{}-{}".format(model, condition, sigma_tag))
                tasks.append((key, "synth",
                              tuple(os.path.join(synth_root, kind) for kind in ("images", "labels", "ignore")),
                              os.path.join(path_experiment, "test-synthetic",
                                           "test-daylight-synth-{}-{}".format(condition, sigma_tag),
                                           "predictions_raw.json"),
                              "synthetic"))

    for task in tasks:
        if not os.path.isfile(task[3]):
            raise FileNotFoundError("predictions not found: '{}'".format(task[3]))
    print("Calibrations: {} ({} converged), legs: {}".format(
        len(calibrations), sum(c["converged"] for c in calibrations.values()), len(tasks)))

    # independent resamples for real and synthetic legs (different sequences)
    n_sequences = {}
    for name in ["test-{}".format(c) for c in CONDITIONS] + ["synthetic"]:
        task = next(t for t in tasks if t[4] == name)
        n_sequences[name] = len(load_eval_set(*task[2])["sequence_ids"])
    for index, name in enumerate(sorted(n_sequences)):
        WEIGHTS[name] = resample_weights(n_sequences[name], N_PAIRED_RESAMPLES,
                                         np.random.default_rng([parser.analysis_seed, 100 + index]))
        print("{}: {} sequences".format(name, n_sequences[name]))

    # ========= #
    # BOOTSTRAP #
    # ========= #
    print("\nBootstrap: {} legs, N={} resamples, {} workers".format(len(tasks), N_PAIRED_RESAMPLES, N_WORKERS))
    start = time.time()
    legs = {}
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as pool:
        for done, (key, leg, result) in enumerate(pool.imap_unordered(evaluate_leg, tasks), start=1):
            legs[(key, leg)] = result
            if done % 6 == 0 or done == len(tasks):
                print("  {}/{} ({:.0f}s)".format(done, len(tasks), time.time() - start))

    # ======== #
    # INTERVAL #
    # ======== #
    rows, max_check = [], 0.0
    for (model, seed, condition), calibration in calibrations.items():
        row = {'MODEL': model, 'SEED': seed, 'CONDITION': condition,
               'CONVERGED': calibration["converged"], 'SIGMA*': calibration["sigma_star"],
               'AP50 REAL': calibration["ap50_real"],
               'N POINTS': len(calibration["search"]["iterations"])}

        if not calibration["converged"]:
            row['PAPER'] = "n.i."
            rows.append(row)
            continue

        real, synth = legs[((model, seed, condition), "real")], legs[((model, seed, condition), "synth")]
        # sanity: point estimates reproduce the calibration
        max_check = max(max_check, abs(real["ap50"] - calibration["ap50_real"]),
                        abs(synth["ap50"] - calibration["ap50_synth_achieved"]))

        points = sorted((it["sigma"], it["ap50_synth"]) for it in calibration["search"]["iterations"])
        sigma_range = calibration["search"]["sigma_range"]

        # (a) real-only: AP50_synth(sigma) inside CI95 of AP50 real
        real_ci = percentile_ci(real["ap50_boot"])
        lo_a, flag_lo_a = sigma_at(points, real_ci[1], sigma_range)
        hi_a, flag_hi_a = sigma_at(points, real_ci[0], sigma_range)

        # (b) real + synth: AP50_synth(sigma) within the (centred) CI95 of the real - synth gap
        gap = real["ap50"] - synth["ap50"]
        gap_ci = percentile_ci(real["ap50_boot"] - synth["ap50_boot"])
        lo_b, flag_lo_b = sigma_at(points, calibration["ap50_real"] + (gap_ci[1] - gap), sigma_range)
        hi_b, flag_hi_b = sigma_at(points, calibration["ap50_real"] + (gap_ci[0] - gap), sigma_range)

        row.update({
            'AP50 REAL CI LOW': real_ci[0], 'AP50 REAL CI HIGH': real_ci[1],
            'AP50 SYNTH': synth["ap50"],
            'GAP CI LOW': gap_ci[0], 'GAP CI HIGH': gap_ci[1],
            'SIGMA LO': lo_b, 'SIGMA HI': hi_b, 'FLAG LO': flag_lo_b, 'FLAG HI': flag_hi_b,
            'SIGMA LO (REAL)': lo_a, 'SIGMA HI (REAL)': hi_a, 'FLAG LO (REAL)': flag_lo_a, 'FLAG HI (REAL)': flag_hi_a,
            'N SEQ REAL': real["n_sequences"], 'N SEQ SYNTH': synth["n_sequences"],
            'PAPER': "{:.2f} [{}, {}]".format(calibration["sigma_star"], format_bound(lo_b, flag_lo_b),
                                              format_bound(hi_b, flag_hi_b)),
        })
        rows.append(row)

    print("\nCheck vs calibration json: max |dAP50| = {:.2e}".format(max_check))
    if max_check > 1e-6:
        raise RuntimeError("point estimates do not reproduce the calibration")

    columns = ['MODEL', 'SEED', 'CONDITION', 'CONVERGED', 'PAPER', 'SIGMA*', 'SIGMA LO', 'SIGMA HI', 'FLAG LO',
               'FLAG HI', 'AP50 REAL', 'AP50 REAL CI LOW', 'AP50 REAL CI HIGH', 'AP50 SYNTH', 'GAP CI LOW',
               'GAP CI HIGH', 'SIGMA LO (REAL)', 'SIGMA HI (REAL)', 'FLAG LO (REAL)', 'FLAG HI (REAL)',
               'N POINTS', 'N SEQ REAL', 'N SEQ SYNTH']
    dataframe = pd.DataFrame(rows).reindex(columns=columns)

    # paper table: model x condition rows, one column per seed
    paper = dataframe.pivot(index=['MODEL', 'CONDITION'], columns='SEED', values='PAPER')
    paper = paper.reindex([(m, c) for m in MODELS for c in CONDITIONS])
    paper.columns = ["SEED {}".format(seed) for seed in paper.columns]
    paper = paper.reset_index()

    # ====== #
    # OUTPUT #
    # ====== #
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_name = "Adverse-Weather|dataset={}|split={}|sigma-interval".format(parser.dataset, parser.split)
    path_csv = os.path.join(OUTPUT_DIR, base_name + ".csv")
    path_paper = os.path.join(OUTPUT_DIR, base_name + "-paper.csv")
    path_json = os.path.join(OUTPUT_DIR, base_name + ".json")
    dataframe.to_csv(path_csv, index=False, encoding='utf-8-sig')
    paper.to_csv(path_paper, index=False, encoding='utf-8-sig')
    with open(path_json, "w") as file:
        json.dump({
            "rows": json.loads(dataframe.to_json(orient="records")),
            "n_resamples": N_PAIRED_RESAMPLES,
            "interpolation": "linear between bisection points (calibration search.iterations)",
            "approximate_gap_fraction": APPROXIMATE_GAP_FRACTION,
            "interval_b": "sigma with AP50_synth(sigma) - AP50_real inside the centred CI95 of (real - synth) "
                          "at sigma*, legs resampled independently by sequence",
            "interval_a": "sigma with AP50_synth(sigma) inside the CI95 of AP50 real",
            "analysis_seed": parser.analysis_seed,
            "timestamp": datetime.now().isoformat(),
        }, file, indent=2)

    print("\n" + paper.to_string(index=False))
    print("\n(≈ = bound interpolated over a wide gap between bisection points; n.i. = not identifiable)")
    print("\nSaved:\n  {}\n  {}\n  {}".format(path_csv, path_paper, path_json))


if __name__ == '__main__':
    main()
