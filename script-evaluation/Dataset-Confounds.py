import os
import json
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import yaml
from PIL import Image

from net.evaluation.attributes import ALTITUDE, VIEW, load_sequence_attributes
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE, SIZE_BIN_NAMES
from net.evaluation.paired_bootstrap import load_eval_set
from net.evaluation.size_bins import classify_size, load_size_bins
from net.metrics.vs.read_experiments import read_experiments
from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT

DATA_YAML_DIR = PROJECT_ROOT + "/doc/dataset-yaml"
OUTPUT_DIR = PROJECT_ROOT + "/doc/experiments-metrics"

MODELS = ("yolo11l", "yolo26l", "rtdetr-l")
SEEDS = (0, 1, 2)
SPLITS = ("train-daylight", "test-daylight", "test-night", "test-fog")
CONDITIONS = ("night", "fog")


def split_statistics(dataset_root: str, split: str, attributes: dict, size_bins: dict) -> dict:
    """
    Label-only statistics of one split (GT after ignore-region filtering, as in the evaluation).

    :return: flat dictionary (one csv row) + "_size_shares" (fractions, for the recall decomposition)
    """
    eval_set = load_eval_set(*(os.path.join(dataset_root, kind, split) for kind in ("images", "labels", "ignore")))

    gt_boxes = [box for frame_id in eval_set["frame_ids"] for box in eval_set["gt_by_frame"][frame_id]]
    gt_per_frame = [len(eval_set["gt_by_frame"][frame_id]) for frame_id in eval_set["frame_ids"]]
    areas = np.array([box[2] * box[3] for box in gt_boxes], dtype=float)
    size_counts = Counter(classify_size(box, size_bins) for box in gt_boxes)

    image_sizes = Counter()
    for sequence in eval_set["sequence_ids"]:
        first_frame = eval_set["frames_by_sequence"][sequence][0]
        path_image = next(os.path.join(os.path.join(dataset_root, "images", split), name)
                          for name in os.listdir(os.path.join(dataset_root, "images", split))
                          if os.path.splitext(name)[0] == first_frame)
        with Image.open(path_image) as img:
            image_sizes["{}x{}".format(*img.size)] += len(eval_set["frames_by_sequence"][sequence])

    n_frames = len(eval_set["frame_ids"])
    frames_with = Counter()
    sequences_with = Counter()
    for sequence in eval_set["sequence_ids"]:
        n = len(eval_set["frames_by_sequence"][sequence])
        attribute = attributes.get(sequence)
        if attribute is None:
            frames_with["no attributes"] += n
            sequences_with["no attributes"] += 1
            continue
        for name in ALTITUDE + VIEW + ("long-term",):
            if attribute[name]:
                frames_with[name] += n
                sequences_with[name] += 1

    row = {
        'SPLIT': split,
        'SEQUENCES': len(eval_set["sequence_ids"]),
        'FRAMES': n_frames,
        'GT': len(gt_boxes),
        'GT / FRAME': float(np.mean(gt_per_frame)),
        'GT / FRAME MEDIAN': float(np.median(gt_per_frame)),
        'AREA MEDIAN (px²)': float(np.median(areas)),
        'AREA IQR LOW': float(np.percentile(areas, 25)),
        'AREA IQR HIGH': float(np.percentile(areas, 75)),
    }
    for name in SIZE_BIN_NAMES:
        row['% {}'.format(name.upper())] = 100.0 * size_counts[name] / len(gt_boxes)
    for name in ALTITUDE + VIEW + ("long-term", "no attributes"):
        row['% FRAMES {}'.format(name.upper())] = 100.0 * frames_with[name] / n_frames
    for name in ALTITUDE + VIEW + ("long-term", "no attributes"):
        row['SEQ {}'.format(name.upper())] = sequences_with[name]
    row['IMAGE SIZES'] = "; ".join("{} ({} frames)".format(k, v) for k, v in image_sizes.most_common())
    row['SEQUENCES WITHOUT ATTRIBUTES'] = ",".join(s for s in eval_set["sequence_ids"] if s not in attributes)
    row['_size_shares'] = {name: size_counts[name] / len(gt_boxes) for name in SIZE_BIN_NAMES}
    return row


def mean_std(values, decimals=3) -> str:
    values = np.asarray(values, dtype=float)
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    return "{:.{d}f} ± {:.{d}f}".format(values.mean(), std, d=decimals)


def main():
    """
        | =========================== |
        |      DATASET CONFOUNDS      |
        |        Adverse Weather      |
        | =========================== |

        (1) Label-only statistics of the train / test splits: sequences, frames, GT density,
            box-size distribution (size-bins.json), frame-weighted UAVDT sequence attributes
            (altitude, view, long-term).
        (2) Decomposition of the recall drop daylight -> night / fog (baseline runs, recall at the
            fixed operating point) into a size-COMPOSITION effect and a WITHIN-size-bin effect:
              R_D = sum_b p_D(b) r_D(b),  R_C = sum_b p_C(b) r_C(b),  R_D->C = sum_b p_C(b) r_D(b)
              composition = R_D->C - R_D,  within-bin = R_C - R_D->C,  total = R_C - R_D
        CPU only, labels + existing metrics.json. Output: doc/experiments-metrics/...|dataset-confounds.csv,
        ...|recall-decomposition.csv, ...|recall-decomposition-aggregate.csv and .json

    """

    print("| =========================== |\n"
          "|      DATASET CONFOUNDS      |\n"
          "|        Adverse Weather      |\n"
          "| =========================== |\n")

    parser = parameters()
    with open(os.path.join(DATA_YAML_DIR, "{}|split={}.yaml".format(parser.dataset, parser.split)), "r") as file:
        dataset_root = yaml.safe_load(file)["path"]

    attributes = load_sequence_attributes()
    size_bins = load_size_bins()
    print("Sequence attributes: {} sequences".format(len(attributes)))

    # ================ #
    # SPLIT STATISTICS #
    # ================ #
    statistics = {}
    for split in SPLITS:
        statistics[split] = split_statistics(dataset_root, split, attributes, size_bins)
        print("{}: {} sequences, {} frames, {} GT".format(split, statistics[split]['SEQUENCES'],
                                                       statistics[split]['FRAMES'], statistics[split]['GT']))
    statistics_dataframe = pd.DataFrame([{k: v for k, v in row.items() if not k.startswith('_')}
                                         for row in statistics.values()])

    # ======================= #
    # RECALL DECOMPOSITION    #
    # ======================= #
    experiments = read_experiments()
    rows, max_check = [], 0.0
    for model in MODELS:
        for seed in SEEDS:
            matches = [e['experiment_path'] for e in experiments
                       if (lambda m: m.get('dataset') == parser.dataset and m.get('split') == parser.split and
                           m.get('seed') == str(seed) and m.get('ep') == str(parser.epochs) and
                           m.get('model') == model)(get_experiment_metadata(e['experiment_name']))]
            if len(matches) != 1:
                raise FileNotFoundError("expected 1 baseline run for {} seed={}, found {}".format(model, seed,
                                                                                                 len(matches)))
            metrics = {}
            for split in ("test-daylight",) + tuple("test-{}".format(c) for c in CONDITIONS):
                with open(os.path.join(matches[0], "test", split, "metrics.json"), "r") as file:
                    metrics[split] = json.load(file)["recall"]

            p_d = statistics["test-daylight"]["_size_shares"]
            r_d = metrics["test-daylight"]["by_size"]
            recall_d = sum(p_d[b] * r_d[b] for b in SIZE_BIN_NAMES)
            max_check = max(max_check, abs(recall_d - metrics["test-daylight"]["overall"]))

            for condition in CONDITIONS:
                split = "test-{}".format(condition)
                p_c, r_c = statistics[split]["_size_shares"], metrics[split]["by_size"]
                recall_c = sum(p_c[b] * r_c[b] for b in SIZE_BIN_NAMES)
                max_check = max(max_check, abs(recall_c - metrics[split]["overall"]))
                counterfactual = sum(p_c[b] * r_d[b] for b in SIZE_BIN_NAMES)

                total = recall_c - recall_d
                row = {
                    'MODEL': model, 'SEED': seed, 'CONDITION': condition,
                    'RECALL DAYLIGHT': recall_d, 'RECALL CONDITION': recall_c,
                    'RECALL DAYLIGHT @ CONDITION SIZE MIX': counterfactual,
                    'TOTAL Δ': total,
                    'COMPOSITION Δ': counterfactual - recall_d,
                    'WITHIN-BIN Δ': recall_c - counterfactual,
                    'COMPOSITION SHARE %': 100.0 * (counterfactual - recall_d) / total if total != 0 else float('nan'),
                }
                for b in SIZE_BIN_NAMES:
                    row['Δ RECALL {}'.format(b.upper())] = r_c[b] - r_d[b]
                rows.append(row)

    print("\nCheck sum_b p(b) r(b) vs metrics.json recall: max |d| = {:.2e}".format(max_check))
    if max_check > 1e-9:
        raise RuntimeError("size shares do not reproduce the overall recall of metrics.json")

    decomposition = pd.DataFrame(rows)
    aggregate_rows = []
    for (model, condition), group in decomposition.groupby(['MODEL', 'CONDITION'], sort=False):
        aggregate = {'MODEL': model, 'CONDITION': condition, 'RUNS': len(group)}
        for column in [c for c in decomposition.columns if c not in ('MODEL', 'SEED', 'CONDITION')]:
            aggregate[column] = mean_std(group[column], 1 if column.endswith('%') else 3)
        aggregate_rows.append(aggregate)
    decomposition_aggregate = pd.DataFrame(aggregate_rows)

    # ====== #
    # OUTPUT #
    # ====== #
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    base = "Adverse-Weather|dataset={}|split={}|".format(parser.dataset, parser.split)
    paths = {name: os.path.join(OUTPUT_DIR, base + name + ".csv")
             for name in ("dataset-confounds", "recall-decomposition", "recall-decomposition-aggregate")}
    statistics_dataframe.to_csv(paths["dataset-confounds"], index=False, encoding='utf-8-sig')
    decomposition.to_csv(paths["recall-decomposition"], index=False, encoding='utf-8-sig')
    decomposition_aggregate.to_csv(paths["recall-decomposition-aggregate"], index=False, encoding='utf-8-sig')
    path_json = os.path.join(OUTPUT_DIR, base + "dataset-confounds.json")
    with open(path_json, "w") as file:
        json.dump({
            "split_statistics": json.loads(statistics_dataframe.to_json(orient="records")),
            "size_shares": {split: statistics[split]["_size_shares"] for split in SPLITS},
            "recall_decomposition": json.loads(decomposition.to_json(orient="records")),
            "operating_point_confidence": OPERATING_POINT_CONFIDENCE,
            "size_bins": size_bins,
            "note": "GT after ignore-region filtering; attributes frame-weighted (views are multi-label)",
            "timestamp": datetime.now().isoformat(),
        }, file, indent=2)

    with pd.option_context('display.width', 250, 'display.max_columns', 40):
        print("\n" + statistics_dataframe[['SPLIT', 'SEQUENCES', 'FRAMES', 'GT / FRAME', 'AREA MEDIAN (px²)',
                                           '% SMALL', '% MEDIUM', '% LARGE', '% FRAMES LOW-ALT',
                                           '% FRAMES MEDIUM-ALT', '% FRAMES HIGH-ALT']].round(1).to_string(index=False))
        print("\n" + decomposition_aggregate[['MODEL', 'CONDITION', 'RECALL DAYLIGHT', 'RECALL CONDITION', 'TOTAL Δ',
                                              'COMPOSITION Δ', 'WITHIN-BIN Δ', 'COMPOSITION SHARE %']]
              .to_string(index=False))
    print("\nSaved:\n  " + "\n  ".join(list(paths.values()) + [path_json]))


if __name__ == '__main__':
    main()
