from tqdm import tqdm

RAW_CONFIDENCE_FLOOR = 0.05


def _boxes_from_result(result):
    """
    :param result: one ultralytics.engine.results.Results
    :return: list of {"box": (x,y,w,h) abs px, "score": float}, car class only
    """
    boxes_xyxy = result.boxes.xyxy.cpu().numpy()
    scores = result.boxes.conf.cpu().numpy()
    classes = result.boxes.cls.cpu().numpy()

    frame_preds = []
    for (x1, y1, x2, y2), score, cls in zip(boxes_xyxy, scores, classes):
        if int(cls) != 0:
            continue
        frame_preds.append({"box": (float(x1), float(y1), float(x2 - x1), float(y2 - y1)),
                           "score": float(score)})
    return frame_preds


def run_inference(net, frames, image_size):
    """
    Run the detector once, at its native operating point, over every frame: for
    YOLO this includes its standard NMS; YOLO26/RT-DETR are NMS-free/end-to-end and
    no extra suppression is added -- the library default per-architecture postprocess
    is used as-is, nothing here forces a common NMS across detectors.

    Detections are kept down to RAW_CONFIDENCE_FLOOR (~0) rather than any real
    operating-point threshold, since these raw predictions are cached to disk and
    reused by multiple downstream analyses (AP50 sweep, TIDE at conf=0.25, future
    comparison scripts) that each need their own confidence cut.

    :param frames: list of (frame_id, image_path)
    :return: dict frame_id -> list of {"box": (x,y,w,h) abs px, "score": float}
    """
    predictions = {}

    for frame_id, image_path in tqdm(frames, total=len(frames), desc="Inference"):
        results = net.predict(source=image_path,
                              imgsz=image_size,
                              conf=RAW_CONFIDENCE_FLOOR,
                              save=False,
                              verbose=False)
        predictions[frame_id] = _boxes_from_result(results[0])

    return predictions


def run_inference_arrays(net, frame_ids, images, image_size, desc="Inference"):
    """
    Same as run_inference, but for in-memory images rather than paths -- used by the
    corruption-severity bisection (script-synthetic/Calibrate-Severity.py), where
    corrupted frames are generated in memory and never written to disk. Ultralytics'
    predict() accepts a numpy array (BGR, HxWx3 uint8) as `source` exactly like a
    path, one Results object per call.

    :param frame_ids: list of frame_id
    :param images: list of numpy arrays (BGR uint8, HxWx3), same order/length as frame_ids
    :param desc: tqdm bar label -- callers doing repeated calls (e.g. one per bisection
        sigma) can pass something identifying which call is running
    :return: dict frame_id -> list of {"box": (x,y,w,h) abs px, "score": float}
    """
    predictions = {}

    for frame_id, image in tqdm(zip(frame_ids, images), total=len(frame_ids), desc=desc, leave=False):
        results = net.predict(source=image,
                              imgsz=image_size,
                              conf=RAW_CONFIDENCE_FLOOR,
                              save=False,
                              verbose=False)
        predictions[frame_id] = _boxes_from_result(results[0])

    return predictions
