import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import json

from collections import defaultdict

from datetime import datetime
from PIL import Image

from net.evaluation.bootstrap import (N_BOOTSTRAP_RESAMPLES, bootstrap_ci_diff, bootstrap_ci_diff_matched_recall,
                                      match_confidence_threshold)
from net.evaluation.ignore import filter_ignored
from net.evaluation.io import list_frames, load_gt, load_ignore, load_predictions_raw, sequence_id
from net.evaluation.matching import compute_ap50
from net.evaluation.metrics import (aggregate_over_frames, summarize, ERROR_CATEGORIES, SIZE_BIN_NAMES,
                                    OPERATING_POINT_CONFIDENCE)
from net.evaluation.size_bins import load_size_bins
from net.initialization.ID.experimentID import experimentID
from net.initialization.init import init
from net.initialization.init_synth import init_synth
from net.parameters.parameters import parameters


def load_leg(path_images, path_labels, path_ignore, path_predictions_raw):
    """
    Load one comparison leg (real or synthetic): raw predictions + GT + ignore regions,
    ignore-region-filtered, grouped by sequence -- identical loading/filtering logic to
    Test-Detector.py / Test-Synth-Detector.py, reused rather than reimplemented.

    :return: dict with "frame_ids", "frames_by_sequence", "detections_by_frame", "gt_by_frame"
    """
    predictions_raw = load_predictions_raw(path_predictions_raw)

    frames = list_frames(path_images)
    if not frames:
        raise FileNotFoundError("no images found in '{}'".format(path_images))

    frames_by_sequence = defaultdict(list)
    detections_by_frame = {}
    gt_by_frame = {}

    for frame_id, image_path in frames:
        frames_by_sequence[sequence_id(frame_id)].append(frame_id)

        with Image.open(image_path) as img:
            img_size = img.size  # (width, height)

        gt_boxes = load_gt(path_labels, frame_id, img_size)
        ignore_regions = load_ignore(path_ignore, frame_id)
        raw_dets = predictions_raw.get(frame_id, [])

        kept_dets, _ = filter_ignored(raw_dets, ignore_regions, get_box=lambda d: d["box"])
        kept_gt, _ = filter_ignored(gt_boxes, ignore_regions)

        detections_by_frame[frame_id] = kept_dets
        gt_by_frame[frame_id] = kept_gt

    return {
        "frame_ids": [frame_id for frame_id, _ in frames],
        "frames_by_sequence": dict(frames_by_sequence),
        "detections_by_frame": detections_by_frame,
        "gt_by_frame": gt_by_frame,
    }


def flat_detections(leg):
    return [{"frame": frame_id, "box": d["box"], "score": d["score"]}
            for frame_id in leg["frame_ids"] for d in leg["detections_by_frame"][frame_id]]


RATE_UNITS = {"duplicate": "per TP", "localization_error": "per TP", "background_false_positive": "per 100 frames",
              "missed": "per GT"}


def significant(ci):
    ci_low, ci_high = ci
    return ci_low is not None and (ci_low > 0 or ci_high < 0)


def print_header():
    print("{:36s} {:>10s} {:>10s} {:>10s} {:>20s} {:>8s} {:>6s}".format("metric", "real", "synth", "diff",
                                                                       "CI95 (real-synth)", "p(raw)", "sig?"))


def print_row(name, real_value, synth_value, result):
    ci, p_value = result["ci95"], result["p_value"]
    diff = real_value - synth_value
    flag = "YES" if significant(ci) else "no"
    ci_low, ci_high = ci
    ci_str = "[{:+.3f}, {:+.3f}]".format(ci_low, ci_high) if ci_low is not None else "[n/a, n/a]"
    p_str = "{:.4f}".format(p_value) if p_value is not None else "n/a"
    print("{:36s} {:>10.3f} {:>10.3f} {:>10.3f} {:>20s} {:>8s} {:>6s}".format(name, real_value, synth_value, diff,
                                                                             ci_str, p_str, flag))


def main():
    """ | =========================== |
        |    COMPARE REAL / SYNTH     |
        |        Adverse Weather      |
        | =========================== |

        Compare the error structure of a real adverse-weather condition against its
        calibrated synthetic counterpart, at matched AP50: quantifies the (real - synth)
        differences with sequence-level bootstrap confidence intervals.

    """

    print("| =========================== |\n"
          "|    COMPARE REAL / SYNTH     |\n"
          "|        Adverse Weather      |\n"
          "| =========================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    parser = parameters()
    if parser.condition is None:
        raise ValueError("--condition is required (choices: night, fog)")

    # ============= #
    # EXPERIMENT-ID #
    # ============= #
    print("\n--------------"
          "\nEXPERIMENT-ID:"
          "\n--------------")
    experiment_ID = experimentID(parser=parser)
    print(experiment_ID)

    # ==================== #
    # REAL LEG -- RESOLUTION #
    # ==================== #
    print("\n---------------------"
          "\nREAL LEG RESOLUTION:"
          "\n---------------------")
    parser.test_split = "test-{}".format(parser.condition)
    path_real = init(parser=parser, experiment_ID=experiment_ID)
    print("Experiment folder: {}".format(path_real["experiment"]))
    print("Images: {}".format(path_real["images"]))
    print("Labels: {}".format(path_real["labels"]))
    print("Ignore: {}".format(path_real["ignore"]))

    path_predictions_real = os.path.join(path_real["output"], "predictions_raw.json")
    if not os.path.isfile(path_predictions_real):
        raise FileNotFoundError("real predictions not found: '{}' (run Test-Detector.py --test_split={} first)"
                                .format(path_predictions_real, parser.test_split))

    # =========== #
    # CALIBRATION #
    # =========== #
    print("\n------------"
          "\nCALIBRATION:"
          "\n------------")
    path_calibration = os.path.join(path_real["experiment"], "calibration",
                                    "calibration_{}.json".format(parser.condition))
    if not os.path.isfile(path_calibration):
        raise FileNotFoundError("calibration not found: '{}' (run Calibrate-Severity.py --condition={} first)"
                                .format(path_calibration, parser.condition))
    with open(path_calibration, "r") as file:
        calibration = json.load(file)
    sigma_star = calibration["sigma_star"]
    print("sigma* = {:.4f} (from '{}')".format(sigma_star, path_calibration))

    # ========================= #
    # SYNTHETIC LEG -- RESOLUTION #
    # ========================= #
    print("\n--------------------------"
          "\nSYNTHETIC LEG RESOLUTION:"
          "\n--------------------------")
    sigma_tag = "s{:.3f}".format(sigma_star)
    set_name = "{}-{}-{}".format(parser.model, parser.condition, sigma_tag)
    parser.synthetic_test_split = set_name
    path_synth = init_synth(parser=parser, experiment_ID=experiment_ID)
    print("Images: {}".format(path_synth["images"]))
    print("Labels: {}".format(path_synth["labels"]))
    print("Ignore: {}".format(path_synth["ignore"]))

    path_predictions_synth = os.path.join(path_synth["output"], "predictions_raw.json")
    if not os.path.isfile(path_predictions_synth):
        raise FileNotFoundError("synthetic predictions not found: '{}' (run Test-Synth-Detector.py "
                                "--synthetic_test_split={} first)".format(path_predictions_synth, set_name))

    # ============= #
    # LOAD + FILTER #
    # ============= #
    print("\n---------------"
          "\nLOAD + FILTER:"
          "\n---------------")
    size_bins = load_size_bins()
    real = load_leg(path_real["images"], path_real["labels"], path_real["ignore"], path_predictions_real)
    synth = load_leg(path_synth["images"], path_synth["labels"], path_synth["ignore"], path_predictions_synth)
    print("Real: {} frames, {} sequences".format(len(real["frame_ids"]), len(real["frames_by_sequence"])))
    print("Synth: {} frames, {} sequences".format(len(synth["frame_ids"]), len(synth["frames_by_sequence"])))

    # ================ #
    # POINT ESTIMATES  #
    # ================ #
    print("\n-----------------"
          "\nPOINT ESTIMATES:"
          "\n-----------------")
    ap50_real = compute_ap50(flat_detections(real), real["gt_by_frame"])
    ap50_synth = compute_ap50(flat_detections(synth), synth["gt_by_frame"])
    print("AP50 real: {:.4f} | AP50 synth: {:.4f} | gap: {:+.4f}".format(ap50_real, ap50_synth,
                                                                         ap50_real - ap50_synth))

    summary_real = summarize(aggregate_over_frames(real["frame_ids"], real["detections_by_frame"],
                                                   real["gt_by_frame"], size_bins))
    summary_synth = summarize(aggregate_over_frames(synth["frame_ids"], synth["detections_by_frame"],
                                                    synth["gt_by_frame"], size_bins))

    # recall-by-size at matched overall recall: real stays at the fixed operating
    # point, synth's threshold is re-selected to equalize its overall recall to real's
    matched_threshold, summary_synth_matched = match_confidence_threshold(
        synth["frame_ids"], synth["detections_by_frame"], synth["gt_by_frame"], size_bins,
        target_recall=summary_real["recall_overall"])
    print("Matched-recall threshold (synth): {:.4f} (target recall_overall={:.4f}, achieved={:.4f})"
          .format(matched_threshold, summary_real["recall_overall"], summary_synth_matched["recall_overall"]))

    print("Matched-recall TIDE: real @ {:.2f} (recall={:.4f}) | synth @ tau*={:.4f} (recall={:.4f})"
          .format(OPERATING_POINT_CONFIDENCE, summary_real["recall_overall"], matched_threshold,
                  summary_synth_matched["recall_overall"]))

    # ============================ #
    # BOOTSTRAP CI ON THE DIFFERENCE #
    # ============================ #
    print("\n------------------------------"
          "\nBOOTSTRAP CI (real - synth):"
          "\n------------------------------")
    print("Resampling sequences independently per leg, N={}, analysis_seed={}".format(N_BOOTSTRAP_RESAMPLES,
                                                                                      parser.analysis_seed))
    ci_diff = bootstrap_ci_diff(real["frames_by_sequence"], real["detections_by_frame"], real["gt_by_frame"],
                                synth["frames_by_sequence"], synth["detections_by_frame"], synth["gt_by_frame"],
                                size_bins, seed=parser.analysis_seed)
    boot_matched = bootstrap_ci_diff_matched_recall(
        real["frames_by_sequence"], real["detections_by_frame"], real["gt_by_frame"],
        synth["frames_by_sequence"], synth["detections_by_frame"], synth["gt_by_frame"],
        size_bins, seed=parser.analysis_seed)

    # ======= #
    # METRICS #
    # ======= #
    def metric_entry(real_value, synth_value, result):
        return {
            "real": real_value,
            "synth": synth_value,
            "diff": real_value - synth_value,
            "ci95_diff": result["ci95"],
            "p_value": result["p_value"],  # raw two-sided bootstrap p -- NOT multiplicity-corrected
            "significant": significant(result["ci95"]),
        }

    def tide_entries(summary_r, summary_s, boot):
        shares = {key: metric_entry(summary_r["tide_percentages"][key], summary_s["tide_percentages"][key],
                                    boot[key])
                  for key in ERROR_CATEGORIES}
        rates = {key: metric_entry(summary_r["tide_rates"][key], summary_s["tide_rates"][key],
                                   boot["rate_{}".format(key)])
                 for key in ERROR_CATEGORIES}
        return shares, rates

    # fixed operating point (0.25 on both legs)
    tide, tide_rates_op = tide_entries(summary_real, summary_synth, ci_diff)

    # matched recall: real @ 0.25, synth @ tau*
    tide_matched, tide_rates_matched = tide_entries(summary_real, summary_synth_matched, boot_matched)

    recall_overall = metric_entry(summary_real["recall_overall"], summary_synth["recall_overall"],
                                  ci_diff["recall_overall"])

    recall_by_size_matched = {
        name: metric_entry(summary_real["recall_by_size"][name], summary_synth_matched["recall_by_size"][name],
                           boot_matched["recall_{}".format(name)])
        for name in SIZE_BIN_NAMES
    }

    comparison = {
        "experiment_id": experiment_ID,
        "model": parser.model,
        "condition": parser.condition,
        "sigma_star": sigma_star,
        "synthetic_test_split": set_name,

        "ap50_real": ap50_real,
        "ap50_synth": ap50_synth,

        "tide_percentages": tide,
        "tide_rates": tide_rates_op,
        "recall_overall": recall_overall,
        "recall_by_size_matched": recall_by_size_matched,
        "matched_recall_threshold_synth": matched_threshold,
        "tide_matched_recall": {
            "real_confidence": OPERATING_POINT_CONFIDENCE,
            "real_recall_overall": summary_real["recall_overall"],
            "synth_tau_star": matched_threshold,
            "synth_tau_star_ci95": boot_matched["tau_star"]["ci95"],
            "synth_recall_overall_achieved": summary_synth_matched["recall_overall"],
            "tide_percentages": tide_matched,
            "tide_rates": tide_rates_matched,
        },

        "n_sequences_real": len(real["frames_by_sequence"]),
        "n_sequences_synth": len(synth["frames_by_sequence"]),
        "n_frames_real": len(real["frame_ids"]),
        "n_frames_synth": len(synth["frame_ids"]),
        "n_resamples": N_BOOTSTRAP_RESAMPLES,
        "seed": parser.seed,
        "analysis_seed": parser.analysis_seed,

        "real_predictions_path": path_predictions_real,
        "synth_predictions_path": path_predictions_synth,
        "calibration_path": path_calibration,
        "timestamp": datetime.now().isoformat(),
    }

    # ====== #
    # OUTPUT #
    # ====== #
    print("\n-------"
          "\nOUTPUT:"
          "\n-------")
    comparison_dir = os.path.join(path_real["experiment"], "comparison")
    path_comparison = os.path.join(comparison_dir, "{}.json".format(parser.condition))
    if os.path.exists(path_comparison):
        raise FileExistsError("comparison output already exists: '{}' (a comparison is immutable; remove it by "
                              "hand to regenerate)".format(path_comparison))
    os.makedirs(comparison_dir, exist_ok=True)

    with open(path_comparison, "w") as file:
        json.dump(comparison, file, indent=2)
    print("Comparison saved: {}".format(path_comparison))

    # ====== #
    # REPORT #
    # ====== #
    print("\n-------"
          "\nREPORT:"
          "\n-------")
    print("-- fixed operating point: both legs @ {:.2f} (TIDE shares = % of errors) --"
          .format(OPERATING_POINT_CONFIDENCE))
    print_header()
    for key in ERROR_CATEGORIES:
        print_row("tide.{}".format(key), summary_real["tide_percentages"][key],
                  summary_synth["tide_percentages"][key], ci_diff[key])
    print_row("recall_overall", summary_real["recall_overall"], summary_synth["recall_overall"],
              ci_diff["recall_overall"])
    for key in ERROR_CATEGORIES:
        print_row("rate.{} [{}]".format(key, RATE_UNITS[key]), summary_real["tide_rates"][key],
                  summary_synth["tide_rates"][key], ci_diff["rate_{}".format(key)])

    print("\n-- matched recall: real @ {:.2f} (recall={:.4f}), synth @ tau*={:.4f} (recall={:.4f}, "
          "tau* CI95 [{}, {}]) --".format(OPERATING_POINT_CONFIDENCE, summary_real["recall_overall"],
                                          matched_threshold, summary_synth_matched["recall_overall"],
                                          *["{:.2f}".format(v) if v is not None else "n/a"
                                            for v in boot_matched["tau_star"]["ci95"]]))
    print_header()
    for key in ERROR_CATEGORIES:
        print_row("tide.{} (matched)".format(key), summary_real["tide_percentages"][key],
                  summary_synth_matched["tide_percentages"][key], boot_matched[key])
    for key in ERROR_CATEGORIES:
        print_row("rate.{} [{}] (matched)".format(key, RATE_UNITS[key]), summary_real["tide_rates"][key],
                  summary_synth_matched["tide_rates"][key], boot_matched["rate_{}".format(key)])
    for name in SIZE_BIN_NAMES:
        print_row("recall_by_size[{}] (matched)".format(name), summary_real["recall_by_size"][name],
                  summary_synth_matched["recall_by_size"][name], boot_matched["recall_{}".format(name)])


if __name__ == "__main__":
    main()
