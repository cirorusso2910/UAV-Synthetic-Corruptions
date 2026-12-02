import json
from net.paths import PROJECT_ROOT

SIZE_BINS_PATH = PROJECT_ROOT + "/doc/size-bins.json"


def load_size_bins(path=SIZE_BINS_PATH):
    """
    Load the size-bin thresholds frozen by the dataset project (bbox area in px^2).
    This module only reads them -- it never recomputes bin edges.

    :return: dict {"small": [lo, hi_or_None], "medium": [...], "large": [...]}
    """
    with open(path, "r") as file:
        data = json.load(file)
    return data["bins"]


def classify_size(box, bins):
    """
    :param box: (x,y,w,h) absolute pixels
    :param bins: dict from load_size_bins()
    :return: bin name ("small" / "medium" / "large")
    """
    area = box[2] * box[3]
    for name, (lo, hi) in bins.items():
        if area >= lo and (hi is None or area < hi):
            return name
    raise ValueError("box area {} does not fall into any configured size bin: {}".format(area, bins))
