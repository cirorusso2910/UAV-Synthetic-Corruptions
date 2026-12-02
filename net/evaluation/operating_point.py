"""
Operating-point mismatch re-analysis (real vs calibrated-synthetic), computed from the
SAVED predictions only -- no detector is re-run.

Key idea: with greedy highest-score-first matching, the matches obtained at confidence
tau are exactly the prefix (score >= tau) of the matches obtained at tau=0. Every GT box
therefore has a single "match score" (score of the detection that covers it, -1 if none)
and recall at ANY tau is #{match_score >= tau} / #GT. Matching is done once per leg; every
threshold search / bootstrap / permutation afterwards is pure array arithmetic.

Callers pass legs already ignore-region-filtered (net.evaluation.io / ignore via load_leg).
"""

import numpy as np

from net.evaluation.bootstrap import N_BOOTSTRAP_RESAMPLES, CI_LOW_PERCENTILE, CI_HIGH_PERCENTILE
from net.evaluation.matching import classify_frame_detections, iou_xywh
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE, SIZE_BIN_NAMES
from net.evaluation.size_bins import classify_size

TAU_GRID_STEP = 0.001
TAU_GRID = np.round(np.arange(0.0, 1.0 + TAU_GRID_STEP / 2.0, TAU_GRID_STEP), 10)
TAU_FIXED_IDX = int(np.argmin(np.abs(TAU_GRID - OPERATING_POINT_CONFIDENCE)))
UNMATCHED = -1.0
N_NULL_PERMUTATIONS = 1000


def match_scores(leg, size_bins):
    """
    Per-sequence GT match scores, via the existing classify_frame_detections() at no
    confidence cut (all saved detections).

    :param leg: dict from load_leg()
    :return: dict seq_id -> {"scores": float array (n_gt,), "bins": int array (n_gt,) index in SIZE_BIN_NAMES}
    """
    out = {}
    for seq, frames in leg["frames_by_sequence"].items():
        scores, bins = [], []
        for frame_id in frames:
            dets = leg["detections_by_frame"].get(frame_id, [])
            gts = leg["gt_by_frame"].get(frame_id, [])
            classification = classify_frame_detections(dets, gts)

            frame_scores = [UNMATCHED] * len(gts)
            for i in classification["true_positive"]:
                # same argmax / tie-break as classify_frame_detections
                best_iou, best_gt = 0.0, -1
                for g, gt_box in enumerate(gts):
                    iou = iou_xywh(dets[i]["box"], gt_box)
                    if iou > best_iou:
                        best_iou, best_gt = iou, g
                frame_scores[best_gt] = dets[i]["score"]

            scores.extend(frame_scores)
            bins.extend(SIZE_BIN_NAMES.index(classify_size(gt_box, size_bins)) for gt_box in gts)
        out[seq] = {"scores": np.array(scores, dtype=float), "bins": np.array(bins, dtype=int)}
    return out


def grid_counts(scores_by_seq, seq_ids=None):
    """
    Per-sequence recalled counts on TAU_GRID and GT totals.

    :return: (recalled (n_seq, n_grid, n_bins) int64, gt_total (n_seq, n_bins) int64, seq_ids)
    """
    seq_ids = list(scores_by_seq.keys()) if seq_ids is None else seq_ids
    n_bins = len(SIZE_BIN_NAMES)
    recalled = np.zeros((len(seq_ids), len(TAU_GRID), n_bins), dtype=np.int64)
    gt_total = np.zeros((len(seq_ids), n_bins), dtype=np.int64)
    for i, seq in enumerate(seq_ids):
        scores, bins = scores_by_seq[seq]["scores"], scores_by_seq[seq]["bins"]
        for b in range(n_bins):
            s = scores[bins == b]
            gt_total[i, b] = len(s)
            if len(s):
                recalled[i, :, b] = (s[:, None] >= TAU_GRID[None, :]).sum(axis=0)
    return recalled, gt_total, seq_ids


def _ratio(num, den):
    return np.where(den > 0, num / np.maximum(den, 1), np.nan)


def matched_stats(rec_a, gt_a, rec_b, gt_b):
    """
    a (real) read at the fixed tau; b (synth) read at tau* where its overall recall is
    closest to a's overall recall.

    :param rec_a: (n_grid, n_bins) summed recalled counts of a ;  gt_a: (n_bins,)
    :return: dict with recall_a, recall_b_fixed (overall @0.25), gap_fixed, tau_star_idx,
             recall_b_matched, size_a (n_bins,), size_b_matched (n_bins,), size_diff (n_bins,), or None if undefined
    """
    n_a, n_b = gt_a.sum(), gt_b.sum()
    if n_a <= 0 or n_b <= 0:
        return None
    recall_a = rec_a[TAU_FIXED_IDX].sum() / n_a
    recall_b_grid = rec_b.sum(axis=1) / n_b
    idx = int(np.argmin(np.abs(recall_b_grid - recall_a)))
    size_a = _ratio(rec_a[TAU_FIXED_IDX], gt_a)
    size_b = _ratio(rec_b[idx], gt_b)
    return {
        "recall_a": recall_a,
        "recall_b_fixed": recall_b_grid[TAU_FIXED_IDX],
        "gap_fixed": recall_a - recall_b_grid[TAU_FIXED_IDX],
        "tau_star_idx": idx,
        "recall_b_matched": recall_b_grid[idx],
        "size_a": size_a,
        "size_b_matched": size_b,
        "size_diff": size_a - size_b,
    }


def _ci(values):
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    if len(values) == 0:
        return [None, None]
    return [float(np.percentile(values, CI_LOW_PERCENTILE)), float(np.percentile(values, CI_HIGH_PERCENTILE))]


def excludes_zero(ci):
    return ci[0] is not None and (ci[0] > 0 or ci[1] < 0)


def analyze(real_scores, synth_scores, seed=0, n_resamples=N_BOOTSTRAP_RESAMPLES):
    """
    Point estimates + sequence-level bootstrap (real and synth resampled independently,
    tau* RE-SELECTED inside every resample).
    """
    rec_r, gt_r, seq_r = grid_counts(real_scores)
    rec_s, gt_s, seq_s = grid_counts(synth_scores)

    point = matched_stats(rec_r.sum(axis=0), gt_r.sum(axis=0), rec_s.sum(axis=0), gt_s.sum(axis=0))
    if point is None:
        raise ValueError("no GT in real or synth leg")

    rng = np.random.default_rng(seed)
    n_r, n_s = len(seq_r), len(seq_s)
    gaps = np.full(n_resamples, np.nan)
    taus = np.full(n_resamples, np.nan)
    diffs = np.full((n_resamples, len(SIZE_BIN_NAMES)), np.nan)
    for it in range(n_resamples):
        dr = rng.integers(0, n_r, size=n_r)
        ds = rng.integers(0, n_s, size=n_s)
        st = matched_stats(rec_r[dr].sum(axis=0), gt_r[dr].sum(axis=0), rec_s[ds].sum(axis=0), gt_s[ds].sum(axis=0))
        if st is None:
            continue
        gaps[it] = st["gap_fixed"]
        taus[it] = TAU_GRID[st["tau_star_idx"]]
        diffs[it] = st["size_diff"]

    gap_ci = _ci(gaps)
    size_ci = {name: _ci(diffs[:, b]) for b, name in enumerate(SIZE_BIN_NAMES)}

    # curves (overall recall vs tau), for plotting
    curve_real = (rec_r.sum(axis=0).sum(axis=1) / gt_r.sum()).tolist()
    curve_synth = (rec_s.sum(axis=0).sum(axis=1) / gt_s.sum()).tolist()

    return {
        "tau_fixed": OPERATING_POINT_CONFIDENCE,
        "real_recall_at_fixed": float(point["recall_a"]),
        "synth_recall_at_fixed": float(point["recall_b_fixed"]),
        "gap_fixed": float(point["gap_fixed"]),
        "gap_fixed_ci95": gap_ci,
        "gap_fixed_significant": excludes_zero(gap_ci),
        "tau_star": float(TAU_GRID[point["tau_star_idx"]]),
        "tau_star_ci95": _ci(taus),
        "synth_recall_at_tau_star": float(point["recall_b_matched"]),
        "recall_by_size": {
            name: {
                "real_at_fixed": _f(point["size_a"][b]),
                "synth_at_tau_star": _f(point["size_b_matched"][b]),
                "diff": _f(point["size_diff"][b]),
                "diff_ci95": size_ci[name],
                "significant": excludes_zero(size_ci[name]),
            } for b, name in enumerate(SIZE_BIN_NAMES)
        },
        "n_gt_real": int(gt_r.sum()),
        "n_gt_synth": int(gt_s.sum()),
        "n_sequences_real": n_r,
        "n_sequences_synth": n_s,
        "n_resamples": n_resamples,
        "curve": {"tau": TAU_GRID.tolist(), "real": curve_real, "synth": curve_synth},
    }


def split_half_null(synth_scores, seed=0, n_perm=N_NULL_PERMUTATIONS):
    """
    Synth-vs-synth null: random sequence-level split-half (disjoint halves, odd sequence
    dropped at random); half A = pseudo-real @ fixed tau, half B read at its re-selected tau*.
    Per-size differences should centre on 0; their spread = resolution of the test.
    """
    rec, gt, seq_ids = grid_counts(synth_scores)
    n = len(seq_ids)
    half = n // 2
    if half < 1:
        raise ValueError("need >= 2 synth sequences for split-half null")

    rng = np.random.default_rng(seed)
    diffs = np.full((n_perm, len(SIZE_BIN_NAMES)), np.nan)
    gaps = np.full(n_perm, np.nan)
    for p in range(n_perm):
        perm = rng.permutation(n)
        a, b = perm[:half], perm[half:2 * half]
        st = matched_stats(rec[a].sum(axis=0), gt[a].sum(axis=0), rec[b].sum(axis=0), gt[b].sum(axis=0))
        if st is None:
            continue
        diffs[p] = st["size_diff"]
        gaps[p] = st["gap_fixed"]

    out = {"n_permutations": n_perm, "half_size_sequences": half,
           "gap_fixed": {"mean": _f(np.nanmean(gaps)), "sd": _f(np.nanstd(gaps, ddof=1)), "ci95": _ci(gaps)}}
    for b, name in enumerate(SIZE_BIN_NAMES):
        col = diffs[:, b]
        out[name] = {"mean": _f(np.nanmean(col)), "sd": _f(np.nanstd(col, ddof=1)), "ci95": _ci(col)}
    return out


def _f(x):
    x = float(x)
    return None if x != x else x
