import os
from net.paths import UAVDT_ROOT

# UAVDT sequence-level attributes (attributes/{train,test}/<sequence>_attr.txt), see attributes/readme.txt:
# daylight, night, fog; low-alt, medium-alt, high-alt; front-view, side-view, bird-view; long-term
ATTRIBUTES_DIR = UAVDT_ROOT + "/attributes"
ATTRIBUTE_NAMES = ("daylight", "night", "fog", "low-alt", "medium-alt", "high-alt",
                   "front-view", "side-view", "bird-view", "long-term")

ALTITUDE = ("low-alt", "medium-alt", "high-alt")
VIEW = ("front-view", "side-view", "bird-view")


def load_sequence_attributes(attributes_dir: str = ATTRIBUTES_DIR) -> dict:
    """
    Load the UAVDT sequence-level attributes (both official train and test folders).

    :param attributes_dir: UAVDT attributes folder
    :return: dict sequence_id -> {attribute name: bool} (views are multi-label; a sequence
             without an attribute file is simply absent)
    """
    attributes = {}
    for folder in ("train", "test"):
        path_folder = os.path.join(attributes_dir, folder)
        if not os.path.isdir(path_folder):
            continue
        for filename in sorted(os.listdir(path_folder)):
            if not filename.endswith("_attr.txt"):
                continue
            with open(os.path.join(path_folder, filename), "r") as file:
                values = [int(v) for v in file.read().strip().split(",")]
            if len(values) != len(ATTRIBUTE_NAMES):
                raise ValueError("unexpected attribute format in '{}'".format(filename))
            attributes[filename[:-len("_attr.txt")]] = {name: bool(v) for name, v in zip(ATTRIBUTE_NAMES, values)}
    return attributes
