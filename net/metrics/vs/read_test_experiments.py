import glob
import os
from typing import Any

from net.metrics.vs.read_experiments import _natural_key
from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata


def read_test_experiments(experiments: list[dict[str, str]],
                          split: str = '') -> list[dict[str, Any]]:
    """
    Add the test metrics.json paths to the selected experiments.

    One entry for each evaluation set found in the experiment:
    - real:      <experiment>/test/<test_split>/metrics.json              (Test-Detector.py)
    - synthetic: <experiment>/test-synthetic/<synthetic_set>/metrics.json (Test-Synth-Detector.py)

    Only experiments with train split == split are kept (all experiments if split is '').
    Experiments without any metrics.json (test not run) are skipped.

    :param experiments: List of experiments with name and path.
    :param split: train split to select ('' = all).
    :return: list of {experiment_name, experiment_path, eval_type, eval_set, metrics_test_path}.
    """

    experiments_with_results = []

    for experiment in experiments:
        experiment_name = experiment['experiment_name']

        # split filter
        if split != '' and get_experiment_metadata(experiment_name=experiment_name).get('split', '') != split:
            continue

        for eval_type, folder in (('real', 'test'), ('synthetic', 'test-synthetic')):
            pattern = os.path.join(experiment['experiment_path'], folder, '*', 'metrics.json')

            for metrics_path in sorted(glob.glob(pattern), key=_natural_key):
                experiments_with_results.append({
                    **experiment,
                    'eval_type': eval_type,
                    'eval_set': os.path.basename(os.path.dirname(metrics_path)),
                    'metrics_test_path': metrics_path,
                })

    return experiments_with_results
