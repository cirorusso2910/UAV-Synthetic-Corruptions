"""
Ignore-region-aware detection matching: greedy, highest-confidence-first IoU
assignment, used both for the fixed-operating-point TIDE-style error decomposition
and for the dataset-wide AP50 precision/recall sweep.

Callers must apply ignore-region filtering (net.evaluation.ignore) to both
detections and ground-truth BEFORE calling anything here.
"""

IOU_MATCH_THRESHOLD = 0.5
IOU_LOCALIZATION_LOW = 0.1


def iou_xywh(box_a, box_b):
    """
    box_a, box_b: (x_left, y_top, width, height) absolute pixels
    """
    ax1, ay1, aw, ah = box_a
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = box_b
    bx2, by2 = bx1 + bw, by1 + bh

    left, top = max(ax1, bx1), max(ay1, by1)
    right, bottom = min(ax2, bx2), min(ay2, by2)
    if right <= left or bottom <= top:
        return 0.0

    inter = (right - left) * (bottom - top)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def classify_frame_detections(detections, gt_boxes):
    """
    Greedy TIDE-style categorization for one frame (single class: car), after
    ignore-region filtering has already been applied to both `detections` and `gt_boxes`.

    Categories (per detection, at a fixed confidence operating point):
      - true_positive: best IoU with an as-yet-unmatched GT >= 0.5
      - duplicate: best-matching GT (IoU >= 0.5) was already claimed by a higher-score detection
      - localization_error: best IoU with any GT in [0.1, 0.5)
      - background_fp: best IoU with any GT < 0.1 (or no GT in the frame)

    :param detections: list of dicts {"box": (x,y,w,h), "score": float}, any order
    :param gt_boxes: list of (x,y,w,h) absolute pixels
    :return: dict {"true_positive": [idx,...], "duplicate": [idx,...],
                   "localization_error": [idx,...], "background_fp": [idx,...],
                   "gt_matched": [bool,...]}
    """
    order = sorted(range(len(detections)), key=lambda i: detections[i]["score"], reverse=True)
    gt_matched = [False] * len(gt_boxes)

    result = {"true_positive": [], "duplicate": [], "localization_error": [], "background_fp": []}

    for i in order:
        det_box = detections[i]["box"]
        best_iou, best_gt = 0.0, -1
        for g, gt_box in enumerate(gt_boxes):
            iou = iou_xywh(det_box, gt_box)
            if iou > best_iou:
                best_iou, best_gt = iou, g

        if best_gt == -1:
            result["background_fp"].append(i)
        elif best_iou >= IOU_MATCH_THRESHOLD:
            if not gt_matched[best_gt]:
                gt_matched[best_gt] = True
                result["true_positive"].append(i)
            else:
                result["duplicate"].append(i)
        elif best_iou >= IOU_LOCALIZATION_LOW:
            result["localization_error"].append(i)
        else:
            result["background_fp"].append(i)

    result["gt_matched"] = gt_matched
    return result


def compute_ap50(all_detections, all_gt_by_frame):
    """
    Dataset-wide AP at IoU=0.5 (single class), VOC2010+ interpolated-precision style,
    over already ignore-region-filtered detections/GT.

    :param all_detections: list of {"frame": frame_id, "box": (x,y,w,h), "score": float}
    :param all_gt_by_frame: dict frame_id -> list of (x,y,w,h)
    :return: AP50 (float), or NaN if there is no GT at all
    """
    total_gt = sum(len(v) for v in all_gt_by_frame.values())
    if total_gt == 0:
        return float("nan")

    matched_gt = {frame: [False] * len(boxes) for frame, boxes in all_gt_by_frame.items()}
    detections_sorted = sorted(all_detections, key=lambda d: d["score"], reverse=True)

    tp = [0] * len(detections_sorted)
    fp = [0] * len(detections_sorted)

    for i, det in enumerate(detections_sorted):
        gt_boxes = all_gt_by_frame.get(det["frame"], [])
        flags = matched_gt.get(det["frame"])
        best_iou, best_gt = 0.0, -1
        for g, gt_box in enumerate(gt_boxes):
            iou = iou_xywh(det["box"], gt_box)
            if iou > best_iou:
                best_iou, best_gt = iou, g

        if best_iou >= IOU_MATCH_THRESHOLD and flags is not None and not flags[best_gt]:
            flags[best_gt] = True
            tp[i] = 1
        else:
            fp[i] = 1

    tp_cum = _cumsum(tp)
    fp_cum = _cumsum(fp)
    recalls = [t / total_gt for t in tp_cum]
    precisions = [t / (t + f) if (t + f) > 0 else 0.0 for t, f in zip(tp_cum, fp_cum)]

    return _voc_ap(recalls, precisions)


def _cumsum(values):
    out, running = [], 0
    for v in values:
        running += v
        out.append(running)
    return out


def _voc_ap(recalls, precisions):
    """ VOC2010+ style: monotonic-decreasing precision envelope, integrated over recall """
    m_recalls = [0.0] + list(recalls) + [1.0]
    m_precisions = [0.0] + list(precisions) + [0.0]

    for i in range(len(m_precisions) - 2, -1, -1):
        m_precisions[i] = max(m_precisions[i], m_precisions[i + 1])

    ap = 0.0
    for i in range(1, len(m_recalls)):
        if m_recalls[i] != m_recalls[i - 1]:
            ap += (m_recalls[i] - m_recalls[i - 1]) * m_precisions[i]
    return ap
