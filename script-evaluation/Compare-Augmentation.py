import os
import json
import multiprocessing
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from net.evaluation.ignore import filter_ignored
from net.evaluation.io import list_frames, load_gt, load_ignore, load_predictions_raw, sequence_id
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE
from net.evaluation.paired_bootstrap import (N_PAIRED_RESAMPLES, holm, p_value, percentile_ci, resample_weights,
                                             run_arrays, weighted_ap50, weighted_recall)
from net.metrics.vs.read_experiments import read_experiments
from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT

DATA_YAML_DIR = PROJECT_ROOT + "/doc/dataset-yaml"
OUTPUT_DIR = PROJECT_ROOT + "/doc/experiments-metrics"

MODELS = ("yolo11l", "yolo26l", "rtdetr-l")
SEEDS = (0, 1, 2)
TEST_SPLITS = ("test-daylight", "test-fog", "test-night")

# configuration -> dataset suffix in the experiment-ID
CONFIGURATIONS = {"baseline": "", "full": "-synth-augmented",
                  "night-only": "-synth-augmented-night", "fog-only": "-synth-augmented-fog"}

# (A, B): differences are A - B
COMPARISONS = (("full", "baseline"), ("night-only", "baseline"), ("fog-only", "baseline"),
               ("full", "night-only"), ("full", "fog-only"))

N_WORKERS = min(16, os.cpu_count() or 1)

# filled in main() before the worker pool is forked (read-only in the workers)
SPLIT_DATA = {}
SPLIT_WEIGHTS = {}


def load_split(dataset_root: str, test_split: str) -> dict:
    """
    Load GT and ignore regions of one real test split once (shared by all runs), with the same
    loading/filtering logic as Test-Detector.py.

    :return: dict with "frame_ids", "sequence_ids", "frames_by_sequence", "gt_by_frame", "ignore_by_frame"
    """
    path_images = os.path.join(dataset_root, "images", test_split)
    path_labels = os.path.join(dataset_root, "labels", test_split)
    path_ignore = os.path.join(dataset_root, "ignore", test_split)

    frames = list_frames(path_images)
    if not frames:
        raise FileNotFoundError("no images found in '{}'".format(path_images))

    frames_by_sequence = defaultdict(list)
    gt_by_frame, ignore_by_frame = {}, {}
    for frame_id, image_path in frames:
        frames_by_sequence[sequence_id(frame_id)].append(frame_id)
        with Image.open(image_path) as img:
            img_size = img.size  # (width, height)
        ignore_regions = load_ignore(path_ignore, frame_id)
        gt_by_frame[frame_id], _ = filter_ignored(load_gt(path_labels, frame_id, img_size), ignore_regions)
        ignore_by_frame[frame_id] = ignore_regions

    return {
        "frame_ids": [frame_id for frame_id, _ in frames],
        "sequence_ids": sorted(frames_by_sequence),
        "frames_by_sequence": dict(frames_by_sequence),
        "gt_by_frame": gt_by_frame,
        "ignore_by_frame": ignore_by_frame,
    }


def evaluate_run(task: tuple) -> tuple:
    """
    Worker: point estimate + bootstrap distribution of AP50 and recall@0.25 for one run x test split.

    :param task: (run_key, test_split, predictions_path)
    :return: (run_key, test_split, result dict)
    """
    run_key, test_split, predictions_path = task
    split = SPLIT_DATA[test_split]

    predictions_raw = load_predictions_raw(predictions_path)
    detections_by_frame = {}
    for frame_id in split["frame_ids"]:
        detections_by_frame[frame_id], _ = filter_ignored(predictions_raw.get(frame_id, []),
                                                          split["ignore_by_frame"][frame_id],
                                                          get_box=lambda d: d["box"])

    arrays = run_arrays(split["sequence_ids"], split["frames_by_sequence"], detections_by_frame, split["gt_by_frame"])

    ones = np.ones(len(split["sequence_ids"]))
    weights = SPLIT_WEIGHTS[test_split]
    return run_key, test_split, {
        "ap50": weighted_ap50(arrays, ones),
        "recall": weighted_recall(arrays, ones),
        "ap50_boot": np.array([weighted_ap50(arrays, w) for w in weights]),
        "recall_boot": np.array([weighted_recall(arrays, w) for w in weights]),
    }


def find_runs(dataset: str, split: str, epochs: int) -> dict:
    """
    :return: dict (configuration, model, seed) -> experiment path; raises if a run is missing or ambiguous
    """
    experiments = read_experiments()
    runs = {}
    for configuration, suffix in CONFIGURATIONS.items():
        for model in MODELS:
            for seed in SEEDS:
                matches = [e['experiment_path'] for e in experiments
                           if (lambda m: m.get('dataset') == dataset + suffix and m.get('split') == split and
                               m.get('seed') == str(seed) and m.get('ep') == str(epochs) and
                               m.get('model') == model)(get_experiment_metadata(e['experiment_name']))]
                if len(matches) != 1:
                    raise FileNotFoundError("expected 1 run for {} {} seed={}, found {}".format(
                        configuration, model, seed, len(matches)))
                runs[(configuration, model, seed)] = matches[0]
    return runs


def mean_std(values: list) -> str:
    return "{:.3f} ± {:.3f}".format(np.mean(values), np.std(values, ddof=1) if len(values) > 1 else 0.0)


def main():
    """
        | =========================== |
        |    COMPARE AUGMENTATION     |
        |        Adverse Weather      |
        | =========================== |

        Augmented vs baseline (and full policy vs single-condition ablations) on the real test
        splits: paired sequence-level bootstrap of the seed-averaged AP50 difference
        mean_s AP50(A_s) - mean_s AP50(B_s), same resampled sequences for every model.
        Holm correction over all AP50 comparisons. CPU only.
        Output: doc/experiments-metrics/...|augmentation-comparison.csv and .json

    """

    print("| =========================== |\n"
          "|    COMPARE AUGMENTATION     |\n"
          "|        Adverse Weather      |\n"
          "| =========================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    parser = parameters()

    # ==== #
    # RUNS #
    # ==== #
    runs = find_runs(dataset=parser.dataset, split=parser.split, epochs=parser.epochs)
    print("Runs: {} ({} configurations x {} models x {} seeds)".format(
        len(runs), len(CONFIGURATIONS), len(MODELS), len(SEEDS)))

    tasks = []
    for run_key, path_experiment in runs.items():
        for test_split in TEST_SPLITS:
            predictions_path = os.path.join(path_experiment, "test", test_split, "predictions_raw.json")
            if not os.path.isfile(predictions_path):
                raise FileNotFoundError("predictions not found: '{}'".format(predictions_path))
            tasks.append((run_key, test_split, predictions_path))

    # =========== #
    # TEST SPLITS #
    # =========== #
    with open(os.path.join(DATA_YAML_DIR, "{}|split={}.yaml".format(parser.dataset, parser.split)), "r") as file:
        dataset_root = yaml.safe_load(file)["path"]

    for index, test_split in enumerate(TEST_SPLITS):
        SPLIT_DATA[test_split] = load_split(dataset_root, test_split)
        # paired: one set of resamples per test split, shared by all runs
        rng = np.random.default_rng([parser.analysis_seed, index])
        SPLIT_WEIGHTS[test_split] = resample_weights(len(SPLIT_DATA[test_split]["sequence_ids"]),
                                                     N_PAIRED_RESAMPLES, rng)
        print("{}: {} frames, {} sequences".format(test_split, len(SPLIT_DATA[test_split]["frame_ids"]),
                                                  len(SPLIT_DATA[test_split]["sequence_ids"])))

    # ========= #
    # BOOTSTRAP #
    # ========= #
    print("\nBootstrap: {} tasks, N={} paired resamples, {} workers".format(len(tasks), N_PAIRED_RESAMPLES, N_WORKERS))
    start = time.time()
    results = {}
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as pool:
        for done, (run_key, test_split, result) in enumerate(pool.imap_unordered(evaluate_run, tasks), start=1):
            results[(run_key, test_split)] = result
            if done % 12 == 0 or done == len(tasks):
                print("  {}/{} ({:.0f}s)".format(done, len(tasks), time.time() - start))

    # sanity check: point estimates must reproduce metrics.json of Test-Detector.py
    max_ap_diff, max_recall_diff = 0.0, 0.0
    for (run_key, test_split), result in results.items():
        with open(os.path.join(runs[run_key], "test", test_split, "metrics.json"), "r") as file:
            metrics = json.load(file)
        max_ap_diff = max(max_ap_diff, abs(result["ap50"] - metrics["ap50"]))
        max_recall_diff = max(max_recall_diff, abs(result["recall"] - metrics["recall"]["overall"]))
    print("\nCheck vs metrics.json: max |dAP50| = {:.2e}, max |dRecall| = {:.2e}".format(max_ap_diff, max_recall_diff))
    if max_ap_diff > 1e-6 or max_recall_diff > 1e-6:
        raise RuntimeError("point estimates do not reproduce metrics.json")

    # =========== #
    # COMPARISONS #
    # =========== #
    rows = []
    for model in MODELS:
        for test_split in TEST_SPLITS:
            for config_a, config_b in COMPARISONS:
                ra = [results[((config_a, model, s), test_split)] for s in SEEDS]
                rb = [results[((config_b, model, s), test_split)] for s in SEEDS]

                ap_a, ap_b = [r["ap50"] for r in ra], [r["ap50"] for r in rb]
                diff = np.mean(ap_a) - np.mean(ap_b)
                diff_boot = np.mean([r["ap50_boot"] for r in ra], axis=0) - np.mean([r["ap50_boot"] for r in rb], axis=0)
                seed_diffs = [a - b for a, b in zip(ap_a, ap_b)]
                seed_sig = sum(not (lo <= 0 <= hi) for lo, hi in
                               (percentile_ci(a["ap50_boot"] - b["ap50_boot"]) for a, b in zip(ra, rb)))

                recall_diff = np.mean([r["recall"] for r in ra]) - np.mean([r["recall"] for r in rb])
                recall_boot = (np.mean([r["recall_boot"] for r in ra], axis=0) -
                               np.mean([r["recall_boot"] for r in rb], axis=0))

                ci = percentile_ci(diff_boot)
                recall_ci = percentile_ci(recall_boot)
                row = {
                    'MODEL': model,
                    'TEST SPLIT': test_split,
                    'COMPARISON': "{} - {}".format(config_a, config_b),
                    'AP50 A': mean_std(ap_a),
                    'AP50 B': mean_std(ap_b),
                    'Δ AP50': diff,
                    'Δ AP50 CI LOW': ci[0],
                    'Δ AP50 CI HIGH': ci[1],
                    'P': p_value(diff_boot),
                }
                for seed, value in zip(SEEDS, seed_diffs):
                    row['Δ AP50 SEED {}'.format(seed)] = value
                row['Δ AP50 SEED STD'] = float(np.std(seed_diffs, ddof=1))
                row['SEED SIG'] = "{}/{}".format(seed_sig, len(SEEDS))
                row['SIGN'] = "+{}/-{}".format(sum(d > 0 for d in seed_diffs), sum(d < 0 for d in seed_diffs))
                row['Δ RECALL @{}'.format(OPERATING_POINT_CONFIDENCE)] = recall_diff
                row['Δ RECALL CI LOW'], row['Δ RECALL CI HIGH'] = recall_ci
                row['P RECALL'] = p_value(recall_boot)
                rows.append(row)

    # Holm over all AP50 comparisons
    for row, p_holm in zip(rows, holm([row['P'] for row in rows])):
        row['P HOLM'] = p_holm
        row['SIG HOLM'] = p_holm < 0.05
        row['PAPER'] = "{:+.3f} [{:+.3f}, {:+.3f}]{}".format(row['Δ AP50'], row['Δ AP50 CI LOW'],
                                                            row['Δ AP50 CI HIGH'], "*" if row['SIG HOLM'] else "")

    columns = ['MODEL', 'TEST SPLIT', 'COMPARISON', 'AP50 A', 'AP50 B', 'PAPER', 'Δ AP50', 'Δ AP50 CI LOW',
               'Δ AP50 CI HIGH', 'P', 'P HOLM', 'SIG HOLM', 'Δ AP50 SEED STD', 'SEED SIG', 'SIGN'] + \
              [c for c in rows[0] if c.startswith('Δ AP50 SEED ') and c != 'Δ AP50 SEED STD'] + \
              ['Δ RECALL @{}'.format(OPERATING_POINT_CONFIDENCE), 'Δ RECALL CI LOW', 'Δ RECALL CI HIGH', 'P RECALL']
    dataframe = pd.DataFrame(rows)[columns]

    # ====== #
    # OUTPUT #
    # ====== #
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base_name = "Adverse-Weather|dataset={}|split={}|augmentation-comparison".format(parser.dataset, parser.split)
    path_csv = os.path.join(OUTPUT_DIR, base_name + ".csv")
    path_json = os.path.join(OUTPUT_DIR, base_name + ".json")
    dataframe.to_csv(path_csv, index=False, encoding='utf-8-sig')

    with open(path_json, "w") as file:
        json.dump({
            "comparisons": rows,
            "point_estimates": [{"configuration": k[0][0], "model": k[0][1], "seed": k[0][2], "test_split": k[1],
                                 "ap50": v["ap50"], "recall": v["recall"]} for k, v in sorted(results.items())],
            "runs": {"{}|{}|seed={}".format(*k): v for k, v in runs.items()},
            "n_resamples": N_PAIRED_RESAMPLES,
            "resampling": "paired sequence bootstrap, same sequences for all models of a test split",
            "statistic": "mean over seeds of AP50(A) - mean over seeds of AP50(B)",
            "multiplicity": "Holm over all {} AP50 comparisons".format(len(rows)),
            "operating_point_confidence": OPERATING_POINT_CONFIDENCE,
            "analysis_seed": parser.analysis_seed,
            "sequences": {s: SPLIT_DATA[s]["sequence_ids"] for s in TEST_SPLITS},
            "timestamp": datetime.now().isoformat(),
        }, file, indent=2)

    with pd.option_context('display.width', 250, 'display.max_columns', 20, 'display.max_rows', 100):
        print("\n" + dataframe[['MODEL', 'TEST SPLIT', 'COMPARISON', 'AP50 A', 'AP50 B', 'PAPER', 'P HOLM',
                                'SEED SIG', 'SIGN']].to_string(index=False))
    print("\nSaved:\n  {}\n  {}".format(path_csv, path_json))


if __name__ == '__main__':
    main()
