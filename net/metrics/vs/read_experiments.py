import os
import re
from net.paths import PROJECT_ROOT

EXPERIMENTS_DIR = PROJECT_ROOT + "/experiments"


def _natural_key(text: str) -> list:
    """Natural sort key: 'seed=2' < 'seed=10'."""
    return [int(token) if token.isdigit() else token for token in re.split(r'(\d+)', text)]


def read_experiments(experiments_dir: str = EXPERIMENTS_DIR) -> list[dict[str, str]]:
    """
    Read the experiments available in the experiments folder.

    :param experiments_dir: experiments folder.
    :return: Naturally sorted list of experiment names and paths.
    """

    experiments_list = [
        experiment
        for experiment in os.listdir(experiments_dir)
        if os.path.isdir(os.path.join(experiments_dir, experiment))
    ]

    experiments_list.sort(key=_natural_key)

    return [
        {
            'experiment_name': experiment,
            'experiment_path': os.path.join(experiments_dir, experiment),
        }
        for experiment in experiments_list
    ]
