import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import importlib.util
import json

from datetime import datetime

from net.evaluation.bootstrap import N_BOOTSTRAP_RESAMPLES
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE, SIZE_BIN_NAMES
from net.evaluation.operating_point import analyze, match_scores, split_half_null
from net.evaluation.size_bins import load_size_bins
from net.initialization.ID.experimentID import experimentID
from net.initialization.init import init
from net.initialization.init_synth import init_synth
from net.parameters.parameters import parameters


def _load_compare_module():
    """ Compare-Real-Synth.py has a hyphenated name: load it by path to reuse load_leg() as is """
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "Compare-Real-Synth.py")
    spec = importlib.util.spec_from_file_location("compare_real_synth", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fmt_ci(ci, star):
    if ci[0] is None:
        return "[n/a]"
    return "[{:+.3f},{:+.3f}]{}".format(ci[0], ci[1], "*" if star else " ")


def run_one(compare, parser, size_bins):
    model, condition = parser.model, parser.condition
    experiment_ID = experimentID(parser=parser)

    parser.test_split = "test-{}".format(condition)
    path_real = init(parser=parser, experiment_ID=experiment_ID)
    path_predictions_real = os.path.join(path_real["output"], "predictions_raw.json")
    if not os.path.isfile(path_predictions_real):
        raise FileNotFoundError("real predictions not found: '{}'".format(path_predictions_real))

    path_calibration = os.path.join(path_real["experiment"], "calibration", "calibration_{}.json".format(condition))
    if not os.path.isfile(path_calibration):
        raise FileNotFoundError("calibration not found: '{}'".format(path_calibration))
    with open(path_calibration, "r") as file:
        sigma_star = json.load(file)["sigma_star"]

    set_name = "{}-{}-s{:.3f}".format(model, condition, sigma_star)
    parser.synthetic_test_split = set_name
    path_synth = init_synth(parser=parser, experiment_ID=experiment_ID)
    path_predictions_synth = os.path.join(path_synth["output"], "predictions_raw.json")
    if not os.path.isfile(path_predictions_synth):
        raise FileNotFoundError("synthetic predictions not found: '{}'".format(path_predictions_synth))

    out_dir = os.path.join(path_real["experiment"], "reanalysis")
    path_out = os.path.join(out_dir, "{}.json".format(condition))
    if os.path.exists(path_out):
        raise FileExistsError("reanalysis output already exists: '{}' (immutable; remove by hand to regenerate)"
                              .format(path_out))

    real = compare.load_leg(path_real["images"], path_real["labels"], path_real["ignore"], path_predictions_real)
    synth = compare.load_leg(path_synth["images"], path_synth["labels"], path_synth["ignore"],
                             path_predictions_synth)
    real_scores = match_scores(real, size_bins)
    synth_scores = match_scores(synth, size_bins)

    result = analyze(real_scores, synth_scores, seed=parser.analysis_seed)
    result["null_synth_vs_synth"] = split_half_null(synth_scores, seed=parser.analysis_seed)
    result.update({
        "experiment_id": experiment_ID, "model": model, "condition": condition, "sigma_star": sigma_star,
        "synthetic_test_split": set_name, "seed": parser.seed, "analysis_seed": parser.analysis_seed,
        "iou_match": 0.5, "ioa_ignore": 0.5,
        "real_predictions_path": path_predictions_real, "synth_predictions_path": path_predictions_synth,
        "timestamp": datetime.now().isoformat(),
    })

    os.makedirs(out_dir, exist_ok=True)
    with open(path_out, "w") as file:
        json.dump(result, file, indent=2)
    print("Saved: {}".format(path_out))
    return result, out_dir


def print_table(results):
    print("\n{:10s} {:6s} {:>8s} {:>8s} {:>8s} {:>6s}".format("detector", "cond", "R@0.25", "S@0.25", "gap", "tau*"))
    for r in results:
        print("{:10s} {:6s} {:8.3f} {:8.3f} {:+8.3f} {:6.3f}  gap CI {}".format(
            r["model"], r["condition"], r["real_recall_at_fixed"], r["synth_recall_at_fixed"], r["gap_fixed"],
            r["tau_star"], fmt_ci(r["gap_fixed_ci95"], r["gap_fixed_significant"])))
        for name in SIZE_BIN_NAMES:
            s, n = r["recall_by_size"][name], r["null_synth_vs_synth"][name]
            print("    {:7s} real {:.3f} synth@tau* {:.3f} diff {:+.3f} CI {}   | null mean {:+.3f} sd {:.3f} CI {}"
                  .format(name, s["real_at_fixed"], s["synth_at_tau_star"], s["diff"],
                          fmt_ci(s["diff_ci95"], s["significant"]), n["mean"], n["sd"], fmt_ci(n["ci95"], False)))
    print("\n* = CI excludes 0 (2.5/97.5 sequence-level bootstrap, tau* re-selected per resample)")


def save_figure(result, path_fig):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figure skipped")
        return

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(result["curve"]["tau"], result["curve"]["real"], label="real")
    ax.plot(result["curve"]["tau"], result["curve"]["synth"], label="synth")
    ax.axvline(OPERATING_POINT_CONFIDENCE, color="gray", ls="--", lw=1, label="tau=0.25")
    ax.axvline(result["tau_star"], color="red", ls=":", lw=1, label="tau*={:.3f}".format(result["tau_star"]))
    ax.set_title("{} / {}".format(result["model"], result["condition"]))
    ax.set_xlabel("confidence threshold")
    ax.set_ylabel("overall recall")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path_fig, dpi=150)
    print("Figure saved: {}".format(path_fig))


def main():
    """ | =========================== |
        |   OPERATING-POINT REANALYSIS |
        |        Adverse Weather      |
        | =========================== |

        Re-analysis of the real/synth operating-point mismatch from SAVED predictions only
        (no inference): match-score recall curves, tau* matching, sequence-level bootstrap,
        synth-vs-synth split-half null. One detector (--model) x one condition (--condition)
        per run, same parameters as Compare-Real-Synth.py.
    """
    parser = parameters()
    if parser.condition is None:
        raise ValueError("--condition is required (choices: night, fog)")

    compare = _load_compare_module()
    size_bins = load_size_bins()
    print("model={}, condition={}, tau={}, IoU 0.5, IoA 0.5, car only, {} resamples, seed={}, analysis_seed={}".format(
        parser.model, parser.condition, OPERATING_POINT_CONFIDENCE, N_BOOTSTRAP_RESAMPLES, parser.seed,
        parser.analysis_seed))

    result, out_dir = run_one(compare, parser, size_bins)
    print_table([result])
    save_figure(result, os.path.join(out_dir, "{}.png".format(parser.condition)))


if __name__ == "__main__":
    main()
