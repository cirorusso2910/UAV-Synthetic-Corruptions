import argparse
import os
import yaml
from net.paths import PROJECT_ROOT

DATA_YAML_DIR = PROJECT_ROOT + "/doc/dataset-yaml"


def init_synth(parser: argparse.Namespace,
               experiment_ID: str) -> dict:
    """
    Initialize synth experiment: create experiments/<experiment-ID> folder and resolve the data-YAML path

    :param parser: parser of parameters-parsing
    :param experiment_ID: experiment-ID
    :return: dict of experiment path and data-YAML path
    """

    # ---------- #
    # EXPERIMENT #
    # ---------- #
    experiments_dir = PROJECT_ROOT + "/experiments"
    path_experiment = os.path.join(experiments_dir, experiment_ID)
    # create experiment directory
    os.makedirs(path_experiment, exist_ok=True)

    # log
    path_log = os.path.join(path_experiment, "log")
    # create log directory
    os.makedirs(path_log, exist_ok=True)

    # ------------ #
    # DATASET YAML #
    # ------------ #
    # data-YAML is pre-generated (read-only), named <dataset>|split=<split>.yaml
    path_data_yaml = os.path.join(DATA_YAML_DIR, "{}|split={}.yaml".format(parser.dataset, parser.split))
    if not os.path.isfile(path_data_yaml):
        raise FileNotFoundError("data-YAML not found: '{}'".format(path_data_yaml))

    with open(path_data_yaml, "r") as file:
        data_yaml = yaml.safe_load(file)

    dataset_root = os.path.join(data_yaml["path"], "synthetic", parser.synthetic_test_split)

    path_images = os.path.join(dataset_root, "images")
    path_labels = os.path.join(dataset_root, "labels")
    path_ignore = os.path.join(dataset_root, "ignore")

    # ------ #
    # OUTPUT #
    # ------ #
    # synthetic_test_split format: "<model>-<condition>-s<sigma>" (see Generate-Synthetic.py set_name)
    model_prefix = parser.model + "-"
    if not parser.synthetic_test_split.startswith(model_prefix):
        raise ValueError("--synthetic_test_split '{}' does not start with model prefix '{}'"
                         .format(parser.synthetic_test_split, model_prefix))
    condition_sigma = parser.synthetic_test_split[len(model_prefix):]

    # test-output
    path_output = os.path.join(path_experiment, "test-synthetic", "test-daylight-synth-{}".format(condition_sigma))
    # create test directory
    os.makedirs(path_output, exist_ok=True)

    # predictions-raw
    path_predictions_raw = os.path.join(path_output, "predictions_raw.json")

    # ------- #
    # WEIGHTS #
    # ------- #
    # best-model
    path_weights = os.path.join(path_experiment, "weights", "best.pt")

    path = {
        "experiment": path_experiment,
        "log": path_log,

        "data_yaml": path_data_yaml,
        "images": path_images,
        "labels": path_labels,
        "ignore": path_ignore,

        "output": path_output,
        "predictions_raw": path_predictions_raw,

        'weights': path_weights,

    }

    return path
