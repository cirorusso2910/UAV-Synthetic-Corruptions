import argparse
import os

from ultralytics import RTDETR, YOLO
from net.paths import PROJECT_ROOT

WEIGHTS_DIR = PROJECT_ROOT + "/doc/weights"

# detector registry: one entry per --model key, selecting readable name + COCO-pretrained
# weights + correct loader class (no scattered if/elif on the model name)
DETECTORS = {
    "yolo11s": {"name": "YOLO11", "weights": "yolo11s.pt", "loader": YOLO},
    "yolo26s": {"name": "YOLO26", "weights": "yolo26s.pt", "loader": YOLO},
    "yolo11l": {"name": "YOLO11", "weights": "yolo11l.pt", "loader": YOLO},
    "yolo26l": {"name": "YOLO26", "weights": "yolo26l.pt", "loader": YOLO},
    "rtdetr-l": {"name": "RT-DETR", "weights": "rtdetr-l.pt", "loader": RTDETR},
}


def model(parser: argparse.Namespace):
    """
    Initialize detector model from COCO-pretrained weights (loaded locally from
    WEIGHTS_DIR, so ultralytics does not re-download them on every run)

    :param parser: parser of parameters-parsing
    :return: detector model
    """

    detector = DETECTORS[parser.model]
    path_weights = os.path.join(WEIGHTS_DIR, detector["weights"])
    net = detector["loader"](path_weights)

    return net


def load_trained(parser: argparse.Namespace, path_weights: str):
    """
    Load a trained detector directly from its fine-tuned weights (best.pt), using the
    loader class registered for --model (YOLO vs RTDETR)

    :param parser: parser of parameters-parsing
    :param path_weights: path to trained weights (best.pt)
    :return: detector model
    """

    detector = DETECTORS[parser.model]
    net = detector["loader"](path_weights)

    return net
