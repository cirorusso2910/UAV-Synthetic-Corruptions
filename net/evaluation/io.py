import glob
import json
import os

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
CAR_CLASS_ID = 0


def list_frames(path_images):
    """
    :param path_images: images/<test-split> directory
    :return: sorted list of (frame_id, image_path); frame_id is the filename stem
    """
    files = []
    for ext in IMAGE_EXTENSIONS:
        files.extend(glob.glob(os.path.join(path_images, "*" + ext)))
    return sorted((os.path.splitext(os.path.basename(f))[0], f) for f in files)


def sequence_id(frame_id):
    """
    UAVDT convention: sequence id is the filename prefix before the first underscore,
    e.g. 'M0101_000001' -> 'M0101'. Frames of one sequence are correlated (same track),
    so this grouping is what Phase 4 resamples over.
    """
    return frame_id.split("_", 1)[0]


def _load_boxes_file(path_txt, with_class):
    boxes = []
    if not os.path.isfile(path_txt):
        return boxes

    with open(path_txt, "r") as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue
            if with_class:
                cls, x, y, w, h = parts[:5]
                boxes.append((int(float(cls)), float(x), float(y), float(w), float(h)))
            else:
                x, y, w, h = parts[:4]
                boxes.append((float(x), float(y), float(w), float(h)))
    return boxes


def load_gt(path_labels, frame_id, img_size, car_class_id=CAR_CLASS_ID):
    """
    Ground-truth car boxes for one frame: labels/<test-split>/<frame_id>.txt,
    lines 'class x_center y_center width height' in YOLO format
    (normalized [0,1], center-based).

    :param img_size: (img_width, img_height) of the evaluated frame, used to
        de-normalize the boxes.
    :return: list of (x_left, y_top, w, h) absolute pixels, corner-based
    """
    img_width, img_height = img_size
    path_txt = os.path.join(path_labels, frame_id + ".txt")
    boxes = _load_boxes_file(path_txt, with_class=True)

    gt = []
    for cls, x_center, y_center, w, h in boxes:
        if cls != car_class_id:
            continue
        x_left = (x_center - w / 2) * img_width
        y_top = (y_center - h / 2) * img_height
        w_abs = w * img_width
        h_abs = h * img_height
        gt.append((x_left, y_top, w_abs, h_abs))
    return gt


def load_ignore(path_ignore, frame_id):
    """
    Ignore regions for one frame: ignore/<test-split>/<frame_id>.txt, lines
    'x_left y_top width height' in absolute pixels. Missing file = no ignore regions.

    :return: list of (x,y,w,h) absolute pixels
    """
    path_txt = os.path.join(path_ignore, frame_id + ".txt")
    return _load_boxes_file(path_txt, with_class=False)


def save_predictions_raw(path_json, predictions_by_frame):
    """
    :param predictions_by_frame: dict frame_id -> list of {"box": (x,y,w,h), "score": float}
    """
    serializable = {frame: [{"box": list(d["box"]), "score": d["score"]} for d in dets]
                    for frame, dets in predictions_by_frame.items()}
    with open(path_json, "w") as file:
        json.dump(serializable, file)


def load_predictions_raw(path_json):
    with open(path_json, "r") as file:
        data = json.load(file)
    return {frame: [{"box": tuple(d["box"]), "score": d["score"]} for d in dets]
            for frame, dets in data.items()}
