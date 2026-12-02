"""
Repository paths.

PROJECT_ROOT: root of this repository (experiments/, doc/ and the scripts live here).
UAVDT_ROOT:   root of the prepared UAVDT dataset (frameworks/ultralytics/..., attributes/).
              Taken from the UAVDT_ROOT environment variable if set, otherwise derived from the
              "path" entry of the dataset YAML in doc/dataset-yaml
              (<UAVDT_ROOT>/frameworks/ultralytics/<split>), so the YAML is the single setting to edit.
"""
import glob
import os

import yaml

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _uavdt_root() -> str:
    if os.environ.get("UAVDT_ROOT"):
        return os.environ["UAVDT_ROOT"].rstrip("/")
    for path_yaml in sorted(glob.glob(os.path.join(PROJECT_ROOT, "doc", "dataset-yaml", "*.yaml"))):
        with open(path_yaml, "r") as file:
            dataset_path = str(yaml.safe_load(file).get("path", ""))
        if "/frameworks/" in dataset_path:
            return dataset_path.split("/frameworks/")[0]
    raise RuntimeError("UAVDT root not found: set UAVDT_ROOT or the 'path' entry in doc/dataset-yaml/*.yaml")


UAVDT_ROOT = _uavdt_root()
