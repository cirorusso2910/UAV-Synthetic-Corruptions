"""
Ignore-region exclusion (IoA rule), applied symmetrically to detections and
ground-truth boxes before any TP/FP/FN counting.

Rule: a box is dropped if area(box (inter) ignore) / area(box) >= IGNORE_IOA_THRESHOLD
for ANY ignore region in the frame. This is Intersection-over-(box)-Area, not IoU: a
small box fully inside a much larger ignore region must still be dropped, and IoU would
never trigger in that case since the union stays dominated by the ignore region's area.

Applied to detections: an ignored detection is not counted as a false positive.
Applied to ground-truth: an ignored GT is not counted as a missed detection.
"""

IGNORE_IOA_THRESHOLD = 0.5


def _intersection_area(box, ignore):
    """
    box, ignore: (x_left, y_top, width, height) absolute pixels
    """
    bx1, by1, bw, bh = box
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1, iw, ih = ignore
    ix2, iy2 = ix1 + iw, iy1 + ih

    left = max(bx1, ix1)
    top = max(by1, iy1)
    right = min(bx2, ix2)
    bottom = min(by2, iy2)

    if right <= left or bottom <= top:
        return 0.0
    return (right - left) * (bottom - top)


def is_ignored(box, ignore_regions):
    """
    :param box: (x_left, y_top, width, height) absolute pixels
    :param ignore_regions: list of (x_left, y_top, width, height) absolute pixels
    :return: True if box should be excluded from TP/FP/FN counting
    """
    box_area = box[2] * box[3]
    if box_area <= 0 or not ignore_regions:
        return False

    for ignore in ignore_regions:
        ioa = _intersection_area(box, ignore) / box_area
        if ioa >= IGNORE_IOA_THRESHOLD:
            return True
    return False


def filter_ignored(records, ignore_regions, get_box=lambda r: r):
    """
    :param records: list of boxes, or list of records (e.g. {"box": ..., "score": ...})
    :param ignore_regions: list of (x_left, y_top, width, height) absolute pixels
    :param get_box: accessor returning (x,y,w,h) from a record
    :return: (kept_records, num_removed)
    """
    kept = [r for r in records if not is_ignored(get_box(r), ignore_regions)]
    return kept, len(records) - len(kept)
