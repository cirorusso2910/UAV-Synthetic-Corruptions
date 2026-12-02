"""
Paired sequence-level bootstrap of AP50 (and recall at the fixed operating point) for
models evaluated on the SAME test frames (e.g. augmented vs baseline detector).

Why a dedicated implementation:
- bootstrap_ci_diff (net.evaluation.bootstrap) resamples two INDEPENDENT legs and does not
  cover AP50; here both legs share the test set, so every resample draws the same sequences
  for all models (paired), which removes the test-set variance shared by the two models.
- In compute_ap50 (net.evaluation.matching) the TP/FP flag of a detection depends only on the
  detections of its own frame (greedy, score order, IoU >= 0.5): flags are computed ONCE per
  run. A bootstrap resample is then a vector of per-sequence multiplicities w_s, and AP50 is
  integrated from the globally pre-sorted detections with weighted cumulative sums
  (tp_cum = cumsum(w*tp), fp_cum = cumsum(w*(1-tp)), n_gt = sum_s w_s*n_gt_s). This is exactly
  the AP50 of the concatenated resample: copies of one detection share its score and flag, so
  they only add intermediate PR points whose precision envelope equals the one at the last
  copy (VOC envelope = running max from the right). With w = 1 it equals compute_ap50.
"""

import numpy as np

from net.evaluation.matching import IOU_MATCH_THRESHOLD, iou_xywh
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE

N_PAIRED_RESAMPLES = 10000
CI_LOW_PERCENTILE = 2.5
CI_HIGH_PERCENTILE = 97.5


def run_arrays(sequence_ids: list, frames_by_sequence: dict, detections_by_frame: dict, gt_by_frame: dict,
               confidence_threshold: float = OPERATING_POINT_CONFIDENCE) -> dict:
    """
    Per-run arrays for the weighted AP50 / recall: detections globally sorted by score (stable,
    frame order as in compute_ap50), with TP flag and sequence index.

    :param sequence_ids: ordered sequence ids (index = position, shared by all runs of the test split)
    :param frames_by_sequence: dict sequence_id -> list of frame_id (frame order)
    :param detections_by_frame: dict frame_id -> list of {"box", "score"} (ignore-filtered)
    :param gt_by_frame: dict frame_id -> list of (x,y,w,h) (ignore-filtered)
    :param confidence_threshold: fixed operating point for the recall
    :return: dict {"tp": float array, "seq": int array (sorted by score), "n_gt": per-sequence GT count,
                   "tp_at_threshold": per-sequence TP count with score >= confidence_threshold}
    """
    scores, flags, seqs = [], [], []
    n_gt = np.zeros(len(sequence_ids))
    tp_at_threshold = np.zeros(len(sequence_ids))

    for index, sequence in enumerate(sequence_ids):
        for frame_id in frames_by_sequence[sequence]:
            detections = detections_by_frame[frame_id]
            gt_boxes = gt_by_frame[frame_id]
            n_gt[index] += len(gt_boxes)

            # greedy matching in score order (stable), identical to compute_ap50 restricted to one frame
            matched = [False] * len(gt_boxes)
            for i in sorted(range(len(detections)), key=lambda k: detections[k]["score"], reverse=True):
                best_iou, best_gt = 0.0, -1
                for g, gt_box in enumerate(gt_boxes):
                    iou = iou_xywh(detections[i]["box"], gt_box)
                    if iou > best_iou:
                        best_iou, best_gt = iou, g
                is_tp = best_iou >= IOU_MATCH_THRESHOLD and not matched[best_gt]
                if is_tp:
                    matched[best_gt] = True
                    if detections[i]["score"] >= confidence_threshold:
                        tp_at_threshold[index] += 1

                scores.append(detections[i]["score"])
                flags.append(1.0 if is_tp else 0.0)
                seqs.append(index)

    scores = np.asarray(scores)
    order = np.argsort(-scores, kind="stable")

    return {
        "tp": np.asarray(flags)[order],
        "seq": np.asarray(seqs, dtype=np.int64)[order],
        "n_gt": n_gt,
        "tp_at_threshold": tp_at_threshold,
    }


def weighted_ap50(arrays: dict, weights: np.ndarray) -> float:
    """
    AP50 (VOC2010+ envelope, as compute_ap50) of the resample with per-sequence multiplicities.

    :param arrays: output of run_arrays
    :param weights: per-sequence multiplicity (float array, len = number of sequences)
    :return: AP50 (NaN if the resample has no GT)
    """
    total_gt = float(np.dot(weights, arrays["n_gt"]))
    if total_gt == 0:
        return float("nan")

    w = weights[arrays["seq"]]
    tp_cum = np.cumsum(w * arrays["tp"])
    fp_cum = np.cumsum(w * (1.0 - arrays["tp"]))

    # drop zero-weight detections (sequence not drawn): they add no PR point
    keep = w > 0
    tp_cum, fp_cum = tp_cum[keep], fp_cum[keep]

    recalls = np.concatenate(([0.0], tp_cum / total_gt, [1.0]))
    precisions = np.concatenate(([0.0], tp_cum / np.maximum(tp_cum + fp_cum, 1e-12), [0.0]))
    precisions = np.maximum.accumulate(precisions[::-1])[::-1]

    step = recalls[1:] != recalls[:-1]
    return float(np.sum((recalls[1:] - recalls[:-1])[step] * precisions[1:][step]))


def weighted_recall(arrays: dict, weights: np.ndarray) -> float:
    """ Recall at the fixed operating point of the resample """
    total_gt = float(np.dot(weights, arrays["n_gt"]))
    return float(np.dot(weights, arrays["tp_at_threshold"]) / total_gt) if total_gt > 0 else float("nan")


def resample_weights(n_sequences: int, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    """
    :return: (n_resamples, n_sequences) multiplicities of a sequence bootstrap (draw with replacement)
    """
    draws = rng.integers(0, n_sequences, size=(n_resamples, n_sequences))
    return np.stack([np.bincount(row, minlength=n_sequences) for row in draws]).astype(float)


def percentile_ci(values: np.ndarray) -> list:
    clean = values[~np.isnan(values)]
    return [float(np.percentile(clean, CI_LOW_PERCENTILE)), float(np.percentile(clean, CI_HIGH_PERCENTILE))]


def p_value(values: np.ndarray) -> float:
    """
    Two-sided bootstrap p-value of a difference distribution:
    p = 2 * min(frac(diff <= 0), frac(diff >= 0)), floored at 1/N and capped at 1 (raw, not corrected).
    """
    clean = values[~np.isnan(values)]
    p = 2.0 * min(float(np.mean(clean <= 0)), float(np.mean(clean >= 0)))
    return min(max(p, 1.0 / clean.size), 1.0)


def holm(p_values: list) -> list:
    """ Holm-Bonferroni adjusted p-values (same order as the input) """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p_values[i]))
        adjusted[i] = running
    return adjusted


def load_eval_set(path_images: str, path_labels: str, path_ignore: str) -> dict:
    """
    Load GT and ignore regions of one evaluation set (real test split or synthetic set), with the
    same loading/filtering logic as Test-Detector.py / Test-Synth-Detector.py.

    :return: dict with "frame_ids", "sequence_ids" (sorted), "frames_by_sequence", "gt_by_frame", "ignore_by_frame",
             "image_path_by_frame", "image_size_by_frame" ((width, height))
    """
    from collections import defaultdict

    from PIL import Image

    from net.evaluation.ignore import filter_ignored
    from net.evaluation.io import list_frames, load_gt, load_ignore, sequence_id

    frames = list_frames(path_images)
    if not frames:
        raise FileNotFoundError("no images found in '{}'".format(path_images))

    frames_by_sequence = defaultdict(list)
    gt_by_frame, ignore_by_frame, image_size_by_frame = {}, {}, {}
    for frame_id, image_path in frames:
        frames_by_sequence[sequence_id(frame_id)].append(frame_id)
        with Image.open(image_path) as img:
            img_size = img.size  # (width, height)
        ignore_regions = load_ignore(path_ignore, frame_id)
        gt_by_frame[frame_id], _ = filter_ignored(load_gt(path_labels, frame_id, img_size), ignore_regions)
        ignore_by_frame[frame_id] = ignore_regions
        image_size_by_frame[frame_id] = img_size

    return {
        "frame_ids": [frame_id for frame_id, _ in frames],
        "sequence_ids": sorted(frames_by_sequence),
        "frames_by_sequence": dict(frames_by_sequence),
        "gt_by_frame": gt_by_frame,
        "ignore_by_frame": ignore_by_frame,
        "image_path_by_frame": dict(frames),
        "image_size_by_frame": image_size_by_frame,
    }


def filter_predictions(eval_set: dict, predictions_path: str) -> dict:
    """
    Ignore-filtered detections of one run on one evaluation set (output of load_eval_set).

    :return: dict frame_id -> list of {"box", "score"}
    """
    from net.evaluation.ignore import filter_ignored
    from net.evaluation.io import load_predictions_raw

    predictions_raw = load_predictions_raw(predictions_path)
    detections_by_frame = {}
    for frame_id in eval_set["frame_ids"]:
        detections_by_frame[frame_id], _ = filter_ignored(predictions_raw.get(frame_id, []),
                                                          eval_set["ignore_by_frame"][frame_id],
                                                          get_box=lambda d: d["box"])
    return detections_by_frame


def eval_set_arrays(eval_set: dict, predictions_path: str) -> dict:
    """
    run_arrays of one run on one evaluation set (output of load_eval_set), from its predictions_raw.json.
    """
    from net.evaluation.ignore import filter_ignored
    from net.evaluation.io import load_predictions_raw

    predictions_raw = load_predictions_raw(predictions_path)
    detections_by_frame = {}
    for frame_id in eval_set["frame_ids"]:
        detections_by_frame[frame_id], _ = filter_ignored(predictions_raw.get(frame_id, []),
                                                          eval_set["ignore_by_frame"][frame_id],
                                                          get_box=lambda d: d["box"])
    return run_arrays(eval_set["sequence_ids"], eval_set["frames_by_sequence"], detections_by_frame,
                      eval_set["gt_by_frame"])
