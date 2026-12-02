import os
from typing import Any

from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata

CONDITIONS = ('night', 'fog')


def read_comparison_experiments(experiments: list[dict[str, str]],
                                split: str = '') -> list[dict[str, Any]]:
    """
    Add the real-vs-synthetic comparison paths to the selected experiments.

    One entry for each condition with both files:
    - <experiment>/comparison/<condition>.json  (Compare-Real-Synth.py)
    - <experiment>/reanalysis/<condition>.json  (Operating-Point-Reanalysis.py)

    Only experiments with train split == split are kept (all experiments if split is '').
    Conditions without a comparison (e.g. sigma* not calibrated) are skipped.

    :param experiments: List of experiments with name and path.
    :param split: train split to select ('' = all).
    :return: list of {experiment_name, experiment_path, condition, comparison_path, reanalysis_path}.
    """

    experiments_with_comparison = []

    for experiment in experiments:
        # split filter
        if split != '' and get_experiment_metadata(experiment_name=experiment['experiment_name']).get('split', '') != split:
            continue

        for condition in CONDITIONS:
            comparison_path = os.path.join(experiment['experiment_path'], 'comparison', condition + '.json')
            reanalysis_path = os.path.join(experiment['experiment_path'], 'reanalysis', condition + '.json')

            if os.path.isfile(comparison_path) and os.path.isfile(reanalysis_path):
                experiments_with_comparison.append({
                    **experiment,
                    'condition': condition,
                    'comparison_path': comparison_path,
                    'reanalysis_path': reanalysis_path,
                })

    return experiments_with_comparison
