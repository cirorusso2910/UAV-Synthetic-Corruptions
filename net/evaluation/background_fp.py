"""
Background false positives (TIDE background_fp: best IoU with any GT < 0.1, see
net.evaluation.matching.classify_frame_detections): boxes, per-sequence counts and local
luminance of the image region under each box.

The background_fp status of a detection depends only on its IoU with the GT of its frame, not on
the other detections: the BG FPs at a threshold t >= 0.25 are exactly the BG FPs at 0.25 with
score >= t, so the threshold sweep is computed from the 0.25 list.
"""

from collections import Counter

import numpy as np
from PIL import Image

from net.evaluation.matching import classify_frame_detections
from net.evaluation.metrics import OPERATING_POINT_CONFIDENCE

# a box is "bright" when at least BRIGHT_PIXEL_FRACTION of its pixels have gray level >= BRIGHT_GRAY_LEVEL
# (saturated light sources: headlights, street lamps, reflections)
BRIGHT_GRAY_LEVEL = 230
BRIGHT_PIXEL_FRACTION = 0.01

THRESHOLDS = tuple(round(0.25 + 0.05 * k, 2) for k in range(14))  # 0.25 ... 0.90


def classify_run(eval_set: dict, detections_by_frame: dict,
                 confidence_threshold: float = OPERATING_POINT_CONFIDENCE) -> dict:
    """
    TIDE classification at the operating point, keeping the boxes of background FPs and TPs.

    :param eval_set: output of net.evaluation.paired_bootstrap.load_eval_set
    :param detections_by_frame: dict frame_id -> list of {"box", "score"} (ignore-filtered)
    :return: dict {"background_fp": [(frame_id, box, score)], "true_positive": [(frame_id, box)],
                   "background_fp_by_sequence": Counter, "frames_by_sequence": Counter}
    """
    sequence_of = {frame_id: sequence for sequence, frames in eval_set["frames_by_sequence"].items()
                   for frame_id in frames}
    background_fp, true_positive = [], []
    background_fp_by_sequence = Counter()

    for frame_id in eval_set["frame_ids"]:
        detections = [d for d in detections_by_frame[frame_id] if d["score"] >= confidence_threshold]
        classification = classify_frame_detections(detections, eval_set["gt_by_frame"][frame_id])
        for i in classification["background_fp"]:
            background_fp.append((frame_id, tuple(detections[i]["box"]), detections[i]["score"]))
        background_fp_by_sequence[sequence_of[frame_id]] += len(classification["background_fp"])
        for i in classification["true_positive"]:
            true_positive.append((frame_id, tuple(detections[i]["box"])))

    return {
        "background_fp": background_fp,
        "true_positive": true_positive,
        "background_fp_by_sequence": background_fp_by_sequence,
        "frames_by_sequence": Counter({s: len(f) for s, f in eval_set["frames_by_sequence"].items()}),
    }


def box_luminance(gray: np.ndarray, box: tuple) -> tuple:
    """
    :param gray: HxW uint8 gray image
    :param box: (x, y, w, h) absolute pixels (clipped to the image)
    :return: (mean gray level, fraction of pixels >= BRIGHT_GRAY_LEVEL), (nan, nan) if the clipped box is empty
    """
    height, width = gray.shape
    x0, y0 = max(0, int(np.floor(box[0]))), max(0, int(np.floor(box[1])))
    x1, y1 = min(width, int(np.ceil(box[0] + box[2]))), min(height, int(np.ceil(box[1] + box[3])))
    if x1 <= x0 or y1 <= y0:
        return float("nan"), float("nan")
    patch = gray[y0:y1, x0:x1]
    return float(patch.mean()), float(np.mean(patch >= BRIGHT_GRAY_LEVEL))


def image_luminance(path_image: str, boxes: list) -> tuple:
    """
    :param path_image: image path
    :param boxes: list of (x, y, w, h)
    :return: (frame mean gray level, [(mean gray, bright fraction) for each box])
    """
    with Image.open(path_image) as img:
        gray = np.asarray(img.convert("L"))
    return float(gray.mean()), [box_luminance(gray, box) for box in boxes]


def random_box(box: tuple, image_size: tuple, rng: np.random.Generator) -> tuple:
    """ Box with the same width/height at a uniformly random position inside the image (control) """
    width, height = image_size
    w, h = min(box[2], width), min(box[3], height)
    return float(rng.uniform(0, width - w)), float(rng.uniform(0, height - h)), w, h
