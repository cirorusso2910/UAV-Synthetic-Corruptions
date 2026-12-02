"""
Phase 3 (single fixed test-split) metric aggregation, and the shared per-frame-
subset aggregator reused verbatim by the Phase 4 sequence-level bootstrap.

Detections/GT passed into aggregate_over_frames() are assumed already ignore-
region-filtered (net.evaluation.ignore) -- this module only applies the fixed
confidence operating point on top of that.
"""

from net.evaluation.matching import classify_frame_detections
from net.evaluation.size_bins import classify_size

OPERATING_POINT_CONFIDENCE = 0.25
SIZE_BIN_NAMES = ("small", "medium", "large")
ERROR_CATEGORIES = ("duplicate", "localization_error", "background_false_positive", "missed")


def aggregate_over_frames(frame_ids, detections_by_frame, gt_by_frame, size_bins,
                          confidence_threshold=OPERATING_POINT_CONFIDENCE):
    """
    Recompute TIDE counts + recall (overall/by-size) over an arbitrary multiset of
    frame ids -- repeats allowed, which is what makes this reusable for bootstrap
    resamples (a sequence's frames can be drawn more than once).

    :param frame_ids: list of frame_id, possibly with repeats
    :param detections_by_frame: dict frame_id -> list of {"box", "score"} (ignore-filtered)
    :param gt_by_frame: dict frame_id -> list of (x,y,w,h) (ignore-filtered)
    :param size_bins: dict from net.evaluation.size_bins.load_size_bins()
    :param confidence_threshold: score cutoff applied before matching (default: the
        fixed operating point); overridable for recall-vs-threshold searches (e.g.
        recall-matched comparisons), where it is NOT the fixed operating point
    :return: dict of raw counts/scores (not yet turned into percentages/CI)
    """
    counts = {"true_positive": 0, "duplicate": 0, "localization_error": 0,
             "background_false_positive": 0, "missed": 0}
    n_frames = len(frame_ids)
    background_fp_scores = []
    recall_by_size = {name: {"tp": 0, "total": 0} for name in SIZE_BIN_NAMES}
    recall_overall = {"tp": 0, "total": 0}

    for frame_id in frame_ids:
        detections = detections_by_frame.get(frame_id, [])
        gt_boxes = gt_by_frame.get(frame_id, [])

        detections_at_op = [d for d in detections if d["score"] >= confidence_threshold]
        classification = classify_frame_detections(detections_at_op, gt_boxes)

        counts["true_positive"] += len(classification["true_positive"])
        counts["duplicate"] += len(classification["duplicate"])
        counts["localization_error"] += len(classification["localization_error"])
        counts["background_false_positive"] += len(classification["background_fp"])
        counts["missed"] += classification["gt_matched"].count(False)

        background_fp_scores.extend(detections_at_op[i]["score"] for i in classification["background_fp"])

        for g, gt_box in enumerate(gt_boxes):
            size_name = classify_size(gt_box, size_bins)
            recall_overall["total"] += 1
            recall_by_size[size_name]["total"] += 1
            if classification["gt_matched"][g]:
                recall_overall["tp"] += 1
                recall_by_size[size_name]["tp"] += 1

    return {
        "tide_counts": counts,
        "n_frames": n_frames,
        "background_fp_scores": background_fp_scores,
        "recall_overall": recall_overall,
        "recall_by_size": recall_by_size,
    }


def tide_rates(counts, n_frames, n_gt):
    """
    Absolute TIDE rates (NaN where the denominator is 0):
      duplicate / localization_error: per true positive
      background_false_positive: per 100 frames
      missed: per GT object (= 1 - recall)
    """
    def ratio(num, den, scale=1.0):
        return num / den * scale if den > 0 else float("nan")

    return {
        "duplicate": ratio(counts["duplicate"], counts["true_positive"]),
        "localization_error": ratio(counts["localization_error"], counts["true_positive"]),
        "background_false_positive": ratio(counts["background_false_positive"], n_frames, 100.0),
        "missed": ratio(counts["missed"], n_gt),
    }


def summarize(aggregated):
    """
    Turn aggregate_over_frames() raw counts into percentages/ratios.

    :return: dict with tide_counts, tide_percentages (% of total ERRORS, TP excluded),
             tide_rates (absolute rates, see tide_rates()), recall_overall, recall_by_size, n_gt_overall, n_gt_by_size
    """
    counts = aggregated["tide_counts"]
    error_total = sum(counts[k] for k in ERROR_CATEGORIES)

    percentages = {k: (counts[k] / error_total * 100.0 if error_total > 0 else 0.0)
                  for k in ERROR_CATEGORIES}

    overall = aggregated["recall_overall"]
    recall_overall = overall["tp"] / overall["total"] if overall["total"] > 0 else float("nan")

    recall_by_size = {name: (c["tp"] / c["total"] if c["total"] > 0 else float("nan"))
                      for name, c in aggregated["recall_by_size"].items()}

    return {
        "tide_counts": counts,
        "tide_percentages": percentages,
        "tide_rates": tide_rates(counts, aggregated["n_frames"], overall["total"]),
        "recall_overall": recall_overall,
        "recall_by_size": recall_by_size,
        "n_gt_overall": overall["total"],
        "n_gt_by_size": {name: c["total"] for name, c in aggregated["recall_by_size"].items()},
    }
