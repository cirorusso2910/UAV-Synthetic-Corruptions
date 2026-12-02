"""
Phase 4: sequence-level bootstrap CI. The resampling unit is the UAVDT sequence
(net.evaluation.io.sequence_id), not the frame -- frames within a sequence are
correlated (same track, same condition), so resampling frames independently would
understate variance.
"""

import random

import numpy as np

from net.evaluation.metrics import aggregate_over_frames, summarize, tide_rates, ERROR_CATEGORIES, SIZE_BIN_NAMES, \
    OPERATING_POINT_CONFIDENCE

N_BOOTSTRAP_RESAMPLES = 1000
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5


def bootstrap_ci(frames_by_sequence, detections_by_frame, gt_by_frame, size_bins, seed=0):
    """
    :param frames_by_sequence: dict sequence_id -> list of frame_id
    :param detections_by_frame: dict frame_id -> list of {"box", "score"} (ignore-filtered)
    :param gt_by_frame: dict frame_id -> list of (x,y,w,h) (ignore-filtered)
    :param size_bins: dict from net.evaluation.size_bins.load_size_bins()
    :return: dict {metric_name: [ci_low, ci_high]} for TIDE error percentages and recalls
    """
    rng = random.Random(seed)
    sequence_ids = list(frames_by_sequence.keys())

    samples = {key: [] for key in ERROR_CATEGORIES}
    samples["recall_overall"] = []
    for name in SIZE_BIN_NAMES:
        samples["recall_{}".format(name)] = []

    for _ in range(N_BOOTSTRAP_RESAMPLES):
        drawn_sequences = rng.choices(sequence_ids, k=len(sequence_ids))
        frame_ids = [f for seq in drawn_sequences for f in frames_by_sequence[seq]]

        aggregated = aggregate_over_frames(frame_ids, detections_by_frame, gt_by_frame, size_bins)
        summary = summarize(aggregated)

        for key in ERROR_CATEGORIES:
            samples[key].append(summary["tide_percentages"][key])
        samples["recall_overall"].append(summary["recall_overall"])
        for name in SIZE_BIN_NAMES:
            samples["recall_{}".format(name)].append(summary["recall_by_size"][name])

    return {key: _percentile_ci(values) for key, values in samples.items()}


def _percentile_ci(values):
    clean = sorted(v for v in values if v == v)  # drop NaN (undefined recall/no data in that resample)
    if not clean:
        return [None, None]
    return [_percentile(clean, CI_LOW_PERCENTILE), _percentile(clean, CI_HIGH_PERCENTILE)]


def _p_value(values):
    """
    Two-sided bootstrap p-value on a distribution of differences (a - b):
    p = 2 * min(frac(diff <= 0), frac(diff >= 0)), floored at 1/N_BOOTSTRAP_RESAMPLES and capped at 1.
    Raw (NOT multiplicity-corrected): meant to be pooled across comparison files and corrected globally.
    """
    clean = np.array([v for v in values if v == v], dtype=float)  # drop NaN
    if clean.size == 0:
        return None
    p = 2.0 * min(float(np.mean(clean <= 0)), float(np.mean(clean >= 0)))
    return min(max(p, 1.0 / N_BOOTSTRAP_RESAMPLES), 1.0)


def _ci_and_p(values):
    return {"ci95": _percentile_ci(values), "p_value": _p_value(values)}


def _percentile(sorted_values, pct):
    if len(sorted_values) == 1:
        return sorted_values[0]
    k = (len(sorted_values) - 1) * (pct / 100.0)
    f, c = int(k), min(int(k) + 1, len(sorted_values) - 1)
    if f == c:
        return sorted_values[f]
    return sorted_values[f] + (sorted_values[c] - sorted_values[f]) * (k - f)


def _per_sequence_aggregate(frames_by_sequence, detections_by_frame, gt_by_frame, size_bins,
                            confidence_threshold=OPERATING_POINT_CONFIDENCE):
    """ Aggregate once per sequence (not per bootstrap draw) at a fixed confidence threshold """
    return {seq: aggregate_over_frames(frames, detections_by_frame, gt_by_frame, size_bins,
                                       confidence_threshold=confidence_threshold)
           for seq, frames in frames_by_sequence.items()}


def _sum_aggregated(aggregated_iterable):
    """ Sum raw per-sequence aggregate_over_frames() counts algebraically -- no re-matching """
    counts = {"true_positive": 0, "duplicate": 0, "localization_error": 0,
             "background_false_positive": 0, "missed": 0}
    n_frames = 0
    recall_overall = {"tp": 0, "total": 0}
    recall_by_size = {name: {"tp": 0, "total": 0} for name in SIZE_BIN_NAMES}

    for aggregated in aggregated_iterable:
        n_frames += aggregated["n_frames"]
        for key in counts:
            counts[key] += aggregated["tide_counts"][key]
        recall_overall["tp"] += aggregated["recall_overall"]["tp"]
        recall_overall["total"] += aggregated["recall_overall"]["total"]
        for name in SIZE_BIN_NAMES:
            recall_by_size[name]["tp"] += aggregated["recall_by_size"][name]["tp"]
            recall_by_size[name]["total"] += aggregated["recall_by_size"][name]["total"]

    return {"tide_counts": counts, "n_frames": n_frames, "recall_overall": recall_overall,
            "recall_by_size": recall_by_size}


def bootstrap_ci_diff(frames_by_sequence_a, detections_by_frame_a, gt_by_frame_a,
                      frames_by_sequence_b, detections_by_frame_b, gt_by_frame_b,
                      size_bins, seed=0):
    """
    Sequence-level bootstrap CI on the DIFFERENCE (a - b) between two statistically
    INDEPENDENT legs (e.g. real vs calibrated-synthetic: different sequences -- real
    has the condition's own sequences, synthetic has the daylight-ref sequences -- so
    each leg is resampled separately every iteration, never paired sequence-for-sequence).

    Per-sequence TIDE/recall counts are pre-aggregated ONCE (at the fixed operating
    point) before the loop, so each of the N_BOOTSTRAP_RESAMPLES iterations only sums
    already-computed per-sequence counts instead of redoing detection matching --
    O(n_sequences) per iteration instead of O(n_frames), which is what makes 1000
    iterations instant.

    :return: dict {metric_name: {"ci95": [ci_low, ci_high], "p_value": raw two-sided p}} on (a - b);
             metrics: TIDE shares (ERROR_CATEGORIES keys), absolute TIDE rates ("rate_<category>"),
             "recall_overall", "recall_<size>"
    """
    rng = random.Random(seed)
    seq_ids_a = list(frames_by_sequence_a.keys())
    seq_ids_b = list(frames_by_sequence_b.keys())

    per_seq_a = _per_sequence_aggregate(frames_by_sequence_a, detections_by_frame_a, gt_by_frame_a, size_bins)
    per_seq_b = _per_sequence_aggregate(frames_by_sequence_b, detections_by_frame_b, gt_by_frame_b, size_bins)

    samples = {key: [] for key in ERROR_CATEGORIES}
    samples.update({"rate_{}".format(key): [] for key in ERROR_CATEGORIES})
    samples["recall_overall"] = []
    for name in SIZE_BIN_NAMES:
        samples["recall_{}".format(name)] = []

    for _ in range(N_BOOTSTRAP_RESAMPLES):
        drawn_a = rng.choices(seq_ids_a, k=len(seq_ids_a))
        drawn_b = rng.choices(seq_ids_b, k=len(seq_ids_b))

        summary_a = summarize(_sum_aggregated(per_seq_a[s] for s in drawn_a))
        summary_b = summarize(_sum_aggregated(per_seq_b[s] for s in drawn_b))

        for key in ERROR_CATEGORIES:
            samples[key].append(summary_a["tide_percentages"][key] - summary_b["tide_percentages"][key])
            samples["rate_{}".format(key)].append(summary_a["tide_rates"][key] - summary_b["tide_rates"][key])
        samples["recall_overall"].append(summary_a["recall_overall"] - summary_b["recall_overall"])
        for name in SIZE_BIN_NAMES:
            samples["recall_{}".format(name)].append(
                summary_a["recall_by_size"][name] - summary_b["recall_by_size"][name])

    return {key: _ci_and_p(values) for key, values in samples.items()}


MATCHED_RECALL_TOL = 1e-3
MATCHED_RECALL_MAX_ITER = 25


def match_confidence_threshold(frame_ids, detections_by_frame, gt_by_frame, size_bins, target_recall,
                               tol=MATCHED_RECALL_TOL, max_iter=MATCHED_RECALL_MAX_ITER):
    """
    Bisection over confidence in [0, 1] for the threshold whose overall recall on
    (frame_ids, detections_by_frame, gt_by_frame) is closest to target_recall.
    recall(threshold) is (weakly) monotonically non-increasing in threshold -- raising
    the threshold only removes detections, never creates new matches -- so bisection
    is well-defined.

    Boundary cases (target unreachable even at threshold 0, or already undershot at
    threshold 1) are not errors: bisection still returns the closest threshold found,
    same non-convergence-tolerant spirit as net.synthesis.calibrate.calibrate_sigma.

    :return: (threshold, summary) -- summary is summarize()'s output at that threshold
    """
    def summary_at(threshold):
        return summarize(aggregate_over_frames(frame_ids, detections_by_frame, gt_by_frame, size_bins,
                                                confidence_threshold=threshold))

    lo, hi = 0.0, 1.0
    summary_lo = summary_at(lo)
    best_threshold, best_summary = lo, summary_lo
    best_gap = abs(summary_lo["recall_overall"] - target_recall)

    for _ in range(max_iter):
        mid = (lo + hi) / 2.0
        summary_mid = summary_at(mid)
        gap = summary_mid["recall_overall"] - target_recall

        if abs(gap) < best_gap:
            best_threshold, best_summary, best_gap = mid, summary_mid, abs(gap)
        if abs(gap) < tol:
            return mid, summary_mid

        if gap > 0:
            lo = mid  # recall still above target -> raise threshold
        else:
            hi = mid  # recall already below target -> lower threshold

    return best_threshold, best_summary


DEFAULT_RECALL_MATCH_GRID_STEP = 0.01
TIDE_COUNT_KEYS = ("true_positive", "duplicate", "localization_error", "background_false_positive", "missed")


def _grid_arrays(frames_by_sequence, detections_by_frame, gt_by_frame, size_bins, grid):
    """
    Per-sequence, per-grid-threshold cumulative counts, precomputed ONCE outside any
    bootstrap loop: for every sequence and every confidence threshold in `grid`, the
    TIDE counts (TP, duplicate, localization, background, missed) and the number of GT
    boxes recalled per size-bin (both depend on threshold -- more detections pass at a
    lower threshold), plus the threshold-invariant totals (GT per size-bin, number of
    frames -- read once at grid[0]). Built entirely from the existing
    aggregate_over_frames(); nothing downstream re-matches anything.

    :param grid: 1-D array of confidence thresholds to precompute counts at
    :return: dict with seq_ids, counts (n_seq, n_grid, 5) int64 in TIDE_COUNT_KEYS order,
             recalled (n_seq, n_grid, n_bins) int64, gt_total (n_seq, n_bins) int64, n_frames (n_seq,) int64
    """
    seq_ids = list(frames_by_sequence.keys())
    n_seq, n_grid, n_bins = len(seq_ids), len(grid), len(SIZE_BIN_NAMES)

    counts = np.zeros((n_seq, n_grid, len(TIDE_COUNT_KEYS)), dtype=np.int64)
    recalled = np.zeros((n_seq, n_grid, n_bins), dtype=np.int64)
    gt_total = np.zeros((n_seq, n_bins), dtype=np.int64)
    n_frames = np.zeros(n_seq, dtype=np.int64)

    for i, seq in enumerate(seq_ids):
        frames = frames_by_sequence[seq]
        n_frames[i] = len(frames)
        for g, threshold in enumerate(grid):
            aggregated = aggregate_over_frames(frames, detections_by_frame, gt_by_frame, size_bins,
                                               confidence_threshold=float(threshold))
            for k, key in enumerate(TIDE_COUNT_KEYS):
                counts[i, g, k] = aggregated["tide_counts"][key]
            for s, name in enumerate(SIZE_BIN_NAMES):
                recalled[i, g, s] = aggregated["recall_by_size"][name]["tp"]
                if g == 0:
                    gt_total[i, s] = aggregated["recall_by_size"][name]["total"]

    return {"seq_ids": seq_ids, "counts": counts, "recalled": recalled, "gt_total": gt_total, "n_frames": n_frames}


def _tide_from_counts(counts, n_frames, n_gt):
    """ TIDE shares (% of errors) and absolute rates from one resample's summed counts (TIDE_COUNT_KEYS order) """
    counts_dict = dict(zip(TIDE_COUNT_KEYS, (int(c) for c in counts)))
    error_total = sum(counts_dict[k] for k in ERROR_CATEGORIES)
    shares = {k: (counts_dict[k] / error_total * 100.0 if error_total > 0 else 0.0) for k in ERROR_CATEGORIES}
    return shares, tide_rates(counts_dict, int(n_frames), int(n_gt))


def bootstrap_ci_diff_matched_recall(frames_by_sequence_a, detections_by_frame_a, gt_by_frame_a,
                                     frames_by_sequence_b, detections_by_frame_b, gt_by_frame_b,
                                     size_bins, seed=0, grid_step=DEFAULT_RECALL_MATCH_GRID_STEP):
    """
    Sequence-level bootstrap CI + p-value on the DIFFERENCE (a - b) at a matched overall
    recall: a is read at the fixed OPERATING_POINT_CONFIDENCE, b's confidence threshold
    tau* is re-selected on every resample to equalize b's overall recall to a's on THAT
    resample -- so threshold-selection uncertainty is still propagated into the CI, not
    just the matching-count uncertainty (selecting the threshold once, outside the loop,
    would make the CI optimistic).

    The threshold re-selection does NOT re-run detection matching inside the loop. All
    matching happens ONCE, before the loop, over a confidence grid (step=`grid_step`,
    default 0.01 -> 101 points on [0,1], which contains OPERATING_POINT_CONFIDENCE): for
    every sequence of leg b, aggregate_over_frames() is precomputed at every grid
    threshold and stacked into numpy arrays (_grid_arrays); leg a is pre-aggregated
    the same way at the single fixed operating point. Each of the N_BOOTSTRAP_RESAMPLES
    iterations then does index + sum + argmin over these arrays only: no matching, no
    filtering, no re-aggregation.

    The matched threshold on each resample is the nearest grid point, not an exact
    root -- an approximation bounded by grid_step. Halving grid_step roughly doubles
    the (one-time) precompute cost; it does not touch the N_BOOTSTRAP_RESAMPLES loop.

    :return: dict {metric_name: {"ci95": [ci_low, ci_high], "p_value": raw two-sided p}} on (a - b)
             at matched recall; metrics: "recall_<size>", TIDE shares (ERROR_CATEGORIES keys),
             absolute TIDE rates ("rate_<category>"), and "tau_star" (b's matched threshold,
             a distribution rather than a difference -- its p_value is None)
    """
    rng = np.random.default_rng(seed)

    grid_a = np.array([OPERATING_POINT_CONFIDENCE])
    grid = np.round(np.arange(0.0, 1.0 + grid_step / 2.0, grid_step), 10)
    arrays_a = _grid_arrays(frames_by_sequence_a, detections_by_frame_a, gt_by_frame_a, size_bins, grid_a)
    arrays_b = _grid_arrays(frames_by_sequence_b, detections_by_frame_b, gt_by_frame_b, size_bins, grid)

    n_seq_a = len(arrays_a["seq_ids"])
    n_seq_b = len(arrays_b["seq_ids"])
    n_bins = len(SIZE_BIN_NAMES)

    recall_diffs = np.full((N_BOOTSTRAP_RESAMPLES, n_bins), np.nan)
    tide_diffs = {key: np.full(N_BOOTSTRAP_RESAMPLES, np.nan) for key in ERROR_CATEGORIES}
    rate_diffs = {key: np.full(N_BOOTSTRAP_RESAMPLES, np.nan) for key in ERROR_CATEGORIES}
    tau_star = np.full(N_BOOTSTRAP_RESAMPLES, np.nan)

    for it in range(N_BOOTSTRAP_RESAMPLES):
        drawn_a = rng.integers(0, n_seq_a, size=n_seq_a)
        drawn_b = rng.integers(0, n_seq_b, size=n_seq_b)

        gt_total_a = arrays_a["gt_total"][drawn_a].sum(axis=0)  # (n_bins,)
        gt_total_a_overall = gt_total_a.sum()
        gt_total_b = arrays_b["gt_total"][drawn_b].sum(axis=0)  # (n_bins,)
        gt_total_b_overall = gt_total_b.sum()
        if gt_total_a_overall <= 0 or gt_total_b_overall <= 0:
            continue  # undefined recall on this resample -- dropped as NaN, same as the slow implementation

        recalled_a = arrays_a["recalled"][drawn_a, 0].sum(axis=0)  # (n_bins,)
        target_recall = recalled_a.sum() / gt_total_a_overall
        recall_by_size_a = np.where(gt_total_a > 0, recalled_a / np.maximum(gt_total_a, 1), np.nan)

        recalled_b = arrays_b["recalled"][drawn_b].sum(axis=0)  # (n_grid, n_bins)
        recall_overall_b_grid = recalled_b.sum(axis=1) / gt_total_b_overall  # (n_grid,)
        best_idx = int(np.argmin(np.abs(recall_overall_b_grid - target_recall)))

        recall_by_size_b = np.where(gt_total_b > 0, recalled_b[best_idx] / np.maximum(gt_total_b, 1), np.nan)
        recall_diffs[it] = recall_by_size_a - recall_by_size_b
        tau_star[it] = grid[best_idx]

        shares_a, rates_a = _tide_from_counts(arrays_a["counts"][drawn_a, 0].sum(axis=0),
                                              arrays_a["n_frames"][drawn_a].sum(), gt_total_a_overall)
        shares_b, rates_b = _tide_from_counts(arrays_b["counts"][drawn_b, best_idx].sum(axis=0),
                                              arrays_b["n_frames"][drawn_b].sum(), gt_total_b_overall)
        for key in ERROR_CATEGORIES:
            tide_diffs[key][it] = shares_a[key] - shares_b[key]
            rate_diffs[key][it] = rates_a[key] - rates_b[key]

    result = {}
    for s, name in enumerate(SIZE_BIN_NAMES):
        result["recall_{}".format(name)] = _ci_and_p(recall_diffs[:, s].tolist())
    for key in ERROR_CATEGORIES:
        result[key] = _ci_and_p(tide_diffs[key].tolist())
        result["rate_{}".format(key)] = _ci_and_p(rate_diffs[key].tolist())
    result["tau_star"] = {"ci95": _percentile_ci(tau_star.tolist()), "p_value": None}
    return result
