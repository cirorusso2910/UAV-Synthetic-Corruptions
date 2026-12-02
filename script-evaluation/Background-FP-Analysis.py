import os
import json
import multiprocessing
import time
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd
import yaml

from net.evaluation.background_fp import (BRIGHT_GRAY_LEVEL, BRIGHT_PIXEL_FRACTION, THRESHOLDS, classify_run,
                                          image_luminance, random_box)
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE
from net.evaluation.paired_bootstrap import filter_predictions, load_eval_set
from net.metrics.vs.read_experiments import read_experiments
from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT

DATA_YAML_DIR = PROJECT_ROOT + "/doc/dataset-yaml"
OUTPUT_DIR = PROJECT_ROOT + "/doc/experiments-metrics"

MODELS = ("yolo11l", "yolo26l", "rtdetr-l")
SEEDS = (0, 1, 2)
REAL_SETS = ("test-daylight", "test-night", "test-fog")
SYNTH_CONDITIONS = ("night", "fog")
# evaluation sets on which the local luminance of the boxes is measured
LUMINANCE_SETS = ("test-daylight", "test-night", "test-fog", "synth-night", "synth-fog")
# true positives sampled per run x set for the luminance reference
TP_SAMPLE = 3000

N_WORKERS = min(16, os.cpu_count() or 1)

# filled in main() before the worker pools are forked (read-only in the workers)
REAL_EVAL_SETS = {}
TASK_EVAL_PATHS = {}


def eval_set_of(task_key: tuple) -> dict:
    """ real sets are shared (loaded once in main), synthetic sets are loaded by the worker """
    _, _, set_name = task_key
    return REAL_EVAL_SETS[set_name] if set_name in REAL_EVAL_SETS else load_eval_set(*TASK_EVAL_PATHS[task_key][0])


def classify_task(task_key: tuple) -> tuple:
    """
    Worker (phase 1): background FPs and TPs of one run x evaluation set, plus the boxes whose luminance
    is measured in phase 2 (background FPs, a random same-size control box for each, a TP sample).
    """
    model, seed, set_name = task_key
    eval_set = eval_set_of(task_key)
    paths, predictions_path, background_fp_path = TASK_EVAL_PATHS[task_key]
    result = classify_run(eval_set, filter_predictions(eval_set, predictions_path))

    with open(background_fp_path, "r") as file:
        n_saved = len(json.load(file))
    if n_saved != len(result["background_fp"]):
        raise RuntimeError("{}: {} background FPs vs {} in background_fp_scores.json".format(
            task_key, len(result["background_fp"]), n_saved))

    boxes = []
    if set_name in LUMINANCE_SETS:
        rng = np.random.default_rng([MODELS.index(model), seed, LUMINANCE_SETS.index(set_name)])
        for frame_id, box, _ in result["background_fp"]:
            path_image = eval_set["image_path_by_frame"][frame_id]
            boxes.append((path_image, "fp", box))
            boxes.append((path_image, "random", random_box(box, eval_set["image_size_by_frame"][frame_id], rng)))
        tp = result["true_positive"]
        for index in rng.choice(len(tp), size=min(TP_SAMPLE, len(tp)), replace=False) if tp else []:
            boxes.append((eval_set["image_path_by_frame"][tp[index][0]], "tp", tp[index][1]))

    return task_key, {
        "n_frames": len(eval_set["frame_ids"]),
        "scores": np.array([score for _, _, score in result["background_fp"]]),
        "by_sequence": result["background_fp_by_sequence"],
        "frames_by_sequence": result["frames_by_sequence"],
        "n_true_positive": len(result["true_positive"]),
        "boxes": boxes,
    }


def luminance_task(item: tuple) -> tuple:
    """ Worker (phase 2): luminance of all the boxes (all runs) falling on one image """
    path_image, entries = item
    frame_gray, values = image_luminance(path_image, [box for _, _, box in entries])
    return [(task_key, kind, frame_gray, mean, bright) for (task_key, kind, _), (mean, bright) in zip(entries, values)]


def find_baseline(experiments: list, dataset: str, split: str, epochs: int, model: str, seed: int) -> str:
    matches = [e['experiment_path'] for e in experiments
               if (lambda m: m.get('dataset') == dataset and m.get('split') == split and m.get('seed') == str(seed)
                   and m.get('ep') == str(epochs) and m.get('model') == model)(get_experiment_metadata(e['experiment_name']))]
    if len(matches) != 1:
        raise FileNotFoundError("expected 1 baseline run for {} seed={}, found {}".format(model, seed, len(matches)))
    return matches[0]


def mean_std(values, decimals=3) -> str:
    values = np.asarray([v for v in values if v == v], dtype=float)
    if values.size == 0:
        return ""
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    return "{:.{d}f} ± {:.{d}f}".format(values.mean(), std, d=decimals)


def main():
    """
        | =========================== |
        |   BACKGROUND FP ANALYSIS    |
        |        Adverse Weather      |
        | =========================== |

        Background false positives of the baseline detectors on the real test splits and on the
        calibrated synthetic sets (R2.12: RT-DETR at night):
        (1) rates: BG FP per frame and TIDE share at the operating point, score distribution
        (2) threshold sweep: BG FP per frame for confidence thresholds 0.25 ... 0.90
        (3) concentration: share of BG FPs in the 2 worst sequences, worst-sequence rate
        (4) local luminance: mean gray level and share of "bright" boxes (>= 1% pixels >= 230) for
            BG FPs vs a random same-size box in the same frame (control) vs true positives
        CPU only. Output: doc/experiments-metrics/...|background-fp*.csv and .json

    """

    print("| =========================== |\n"
          "|   BACKGROUND FP ANALYSIS    |\n"
          "|        Adverse Weather      |\n"
          "| =========================== |\n")

    parser = parameters()
    with open(os.path.join(DATA_YAML_DIR, "{}|split={}.yaml".format(parser.dataset, parser.split)), "r") as file:
        dataset_root = yaml.safe_load(file)["path"]

    # ===== #
    # TASKS #
    # ===== #
    experiments = read_experiments()
    metrics_paths = {}
    for model in MODELS:
        for seed in SEEDS:
            path_experiment = find_baseline(experiments, parser.dataset, parser.split, parser.epochs, model, seed)
            for set_name in REAL_SETS:
                output = os.path.join(path_experiment, "test", set_name)
                TASK_EVAL_PATHS[(model, seed, set_name)] = (
                    tuple(os.path.join(dataset_root, kind, set_name) for kind in ("images", "labels", "ignore")),
                    os.path.join(output, "predictions_raw.json"), os.path.join(output, "background_fp_scores.json"))
                metrics_paths[(model, seed, set_name)] = os.path.join(output, "metrics.json")
            for condition in SYNTH_CONDITIONS:
                with open(os.path.join(path_experiment, "calibration", "calibration_{}.json".format(condition)),
                          "r") as file:
                    calibration = json.load(file)
                if not calibration["converged"]:
                    continue
                sigma_tag = "s{:.3f}".format(calibration["sigma_star"])
                synth_root = os.path.join(dataset_root, "synthetic", "{}-{}-{}".format(model, condition, sigma_tag))
                output = os.path.join(path_experiment, "test-synthetic",
                                      "test-daylight-synth-{}-{}".format(condition, sigma_tag))
                key = (model, seed, "synth-{}".format(condition))
                TASK_EVAL_PATHS[key] = (tuple(os.path.join(synth_root, kind) for kind in ("images", "labels", "ignore")),
                                        os.path.join(output, "predictions_raw.json"),
                                        os.path.join(output, "background_fp_scores.json"))
                metrics_paths[key] = os.path.join(output, "metrics.json")
    print("Tasks (run x evaluation set): {}".format(len(TASK_EVAL_PATHS)))

    for set_name in REAL_SETS:
        REAL_EVAL_SETS[set_name] = load_eval_set(*(os.path.join(dataset_root, kind, set_name)
                                                   for kind in ("images", "labels", "ignore")))

    # ======================== #
    # PHASE 1: CLASSIFICATION  #
    # ======================== #
    start = time.time()
    runs = {}
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as pool:
        for done, (task_key, result) in enumerate(pool.imap_unordered(classify_task, list(TASK_EVAL_PATHS)), start=1):
            runs[task_key] = result
            if done % 9 == 0 or done == len(TASK_EVAL_PATHS):
                print("  classification {}/{} ({:.0f}s)".format(done, len(TASK_EVAL_PATHS), time.time() - start))
    print("Check vs background_fp_scores.json: OK (counts identical for all {} tasks)".format(len(runs)))

    # ==================== #
    # PHASE 2: LUMINANCE   #
    # ==================== #
    by_image = defaultdict(list)
    for task_key, result in runs.items():
        for path_image, kind, box in result.pop("boxes"):
            by_image[path_image].append((task_key, kind, box))
    luminance = defaultdict(lambda: defaultdict(list))
    frame_gray = defaultdict(list)
    with multiprocessing.get_context("fork").Pool(N_WORKERS) as pool:
        for done, values in enumerate(pool.imap_unordered(luminance_task, list(by_image.items()), chunksize=64), start=1):
            for task_key, kind, gray, mean, bright in values:
                luminance[task_key][kind].append((mean, bright))
                if kind == "fp":
                    frame_gray[task_key].append(gray)
            if done % 20000 == 0 or done == len(by_image):
                print("  luminance {}/{} images ({:.0f}s)".format(done, len(by_image), time.time() - start))

    # ====== #
    # TABLES #
    # ====== #
    rows, threshold_rows = [], []
    for (model, seed, set_name), result in sorted(runs.items()):
        with open(metrics_paths[(model, seed, set_name)], "r") as file:
            metrics = json.load(file)
        scores, n_frames = result["scores"], result["n_frames"]
        by_sequence = result["by_sequence"]
        total = sum(by_sequence.values())
        worst = sorted(by_sequence.items(), key=lambda kv: kv[1], reverse=True)
        rates = {s: by_sequence[s] / result["frames_by_sequence"][s] for s in result["frames_by_sequence"]}
        worst_rate = max(rates.items(), key=lambda kv: kv[1])

        row = {
            'MODEL': model, 'SEED': seed, 'SET': set_name, 'FRAMES': n_frames,
            'BG FP': len(scores),
            'BG FP / FRAME': len(scores) / n_frames,
            'TIDE % BG FP': metrics["tide"]["percentages"]["background_false_positive"],
            'BG FP / TP': len(scores) / result["n_true_positive"] if result["n_true_positive"] else float('nan'),
            'MEDIAN SCORE': float(np.median(scores)) if len(scores) else float('nan'),
            '% SCORE > 0.5': 100.0 * float(np.mean(scores > 0.5)) if len(scores) else float('nan'),
            'TOP-2 SEQ SHARE %': 100.0 * sum(v for _, v in worst[:2]) / total if total else float('nan'),
            'WORST SEQ': worst_rate[0],
            'WORST SEQ BG FP / FRAME': worst_rate[1],
            'SEQUENCES': len(result["frames_by_sequence"]),
        }
        if set_name in LUMINANCE_SETS:
            for kind in ("fp", "random", "tp"):
                values = np.array(luminance[(model, seed, set_name)][kind], dtype=float).reshape(-1, 2)
                label = {"fp": "BG FP", "random": "RANDOM", "tp": "TP"}[kind]
                row['GRAY {}'.format(label)] = float(np.nanmean(values[:, 0])) if len(values) else float('nan')
                row['% BRIGHT {}'.format(label)] = (100.0 * float(np.nanmean(values[:, 1] >= BRIGHT_PIXEL_FRACTION))
                                                    if len(values) else float('nan'))
            row['BRIGHT ENRICHMENT (BG FP / RANDOM)'] = (row['% BRIGHT BG FP'] / row['% BRIGHT RANDOM']
                                                         if row['% BRIGHT RANDOM'] else float('nan'))
            row['GRAY FRAME'] = float(np.mean(frame_gray[(model, seed, set_name)])) if frame_gray[(model, seed, set_name)] else float('nan')
        rows.append(row)

        for threshold in THRESHOLDS:
            threshold_rows.append({'MODEL': model, 'SEED': seed, 'SET': set_name, 'THRESHOLD': threshold,
                                   'BG FP / FRAME': float(np.sum(scores >= threshold)) / n_frames})

    dataframe = pd.DataFrame(rows)
    thresholds = pd.DataFrame(threshold_rows)

    set_order = REAL_SETS + tuple("synth-{}".format(c) for c in SYNTH_CONDITIONS)
    aggregate_rows = []
    for model in MODELS:
        for set_name in set_order:
            group = dataframe[(dataframe.MODEL == model) & (dataframe.SET == set_name)]
            if group.empty:
                continue
            aggregate = {'MODEL': model, 'SET': set_name, 'RUNS': len(group),
                         'SEEDS': ",".join(str(s) for s in group.SEED)}
            for column in [c for c in dataframe.columns if c not in ('MODEL', 'SEED', 'SET', 'WORST SEQ')]:
                if column in group and group[column].notna().any():
                    decimals = 1 if ('%' in column or 'GRAY' in column) else 3
                    aggregate[column] = mean_std(group[column], decimals)
            aggregate['WORST SEQ'] = ",".join(sorted(set(group['WORST SEQ'])))
            aggregate_rows.append(aggregate)
    aggregate = pd.DataFrame(aggregate_rows)

    threshold_aggregate = (thresholds.groupby(['MODEL', 'SET', 'THRESHOLD'], sort=False)['BG FP / FRAME']
                           .agg(lambda v: mean_std(v, 3)).unstack('THRESHOLD').reset_index())
    threshold_aggregate.columns = [c if isinstance(c, str) else "@{:.2f}".format(c) for c in threshold_aggregate.columns]

    # ====== #
    # OUTPUT #
    # ====== #
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = "Adverse-Weather|dataset={}|split={}|".format(parser.dataset, parser.split)
    paths = {name: os.path.join(OUTPUT_DIR, base + name + ".csv")
             for name in ("background-fp", "background-fp-aggregate", "background-fp-threshold")}
    dataframe.to_csv(paths["background-fp"], index=False, encoding='utf-8-sig')
    aggregate.to_csv(paths["background-fp-aggregate"], index=False, encoding='utf-8-sig')
    threshold_aggregate.to_csv(paths["background-fp-threshold"], index=False, encoding='utf-8-sig')
    path_json = os.path.join(OUTPUT_DIR, base + "background-fp.json")
    with open(path_json, "w") as file:
        json.dump({
            "runs": json.loads(dataframe.to_json(orient="records")),
            "threshold_sweep": json.loads(thresholds.to_json(orient="records")),
            "operating_point_confidence": OPERATING_POINT_CONFIDENCE,
            "bright_gray_level": BRIGHT_GRAY_LEVEL,
            "bright_pixel_fraction": BRIGHT_PIXEL_FRACTION,
            "tp_sample_per_run": TP_SAMPLE,
            "random_control": "same width/height as each BG FP, uniform position in the same frame",
            "timestamp": datetime.now().isoformat(),
        }, file, indent=2)

    with pd.option_context('display.width', 250, 'display.max_columns', 30):
        print("\n" + aggregate[['MODEL', 'SET', 'RUNS', 'BG FP / FRAME', 'TIDE % BG FP', '% SCORE > 0.5',
                                'TOP-2 SEQ SHARE %']].to_string(index=False))
        lum = aggregate[aggregate.SET.isin(LUMINANCE_SETS)]
        print("\n" + lum[['MODEL', 'SET', 'GRAY BG FP', 'GRAY RANDOM', 'GRAY TP', '% BRIGHT BG FP',
                          '% BRIGHT RANDOM', '% BRIGHT TP', 'BRIGHT ENRICHMENT (BG FP / RANDOM)']].to_string(index=False))
    print("\nSaved:\n  " + "\n  ".join(list(paths.values()) + [path_json]))


if __name__ == '__main__':
    main()
