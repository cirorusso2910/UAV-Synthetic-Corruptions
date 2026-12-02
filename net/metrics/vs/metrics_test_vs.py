import json
import re

import pandas as pd

from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata

# columns identifying one run
METADATA_COLUMNS = ['DATASET', 'SPLIT', 'EVAL TYPE', 'EVAL SET', 'SEED', 'EPOCH', 'MODEL', 'GPU']

# synthetic eval set name ends with the calibrated severity: '...-s<sigma*>' (e.g. test-daylight-synth-night-s1.062)
SIGMA_SUFFIX = re.compile(r'-s(\d+\.\d+)$')

# TIDE categories as saved in metrics.json (see net.evaluation.metrics.ERROR_CATEGORIES)
TIDE_LABELS = {
    'duplicate': 'DUPLICATE',
    'localization_error': 'LOCALIZATION ERROR',
    'background_false_positive': 'BACKGROUND FP',
    'missed': 'MISSED',
}


def read_metrics_json(metrics_path: str) -> dict:
    """
    Flatten metrics.json (Test-Detector.py / Test-Synth-Detector.py) into {column: value}.

    Columns: AP50, RECALL, RECALL <size-bin>, TIDE % <category>.
    Size bins are read from the json itself (not recomputed).
    Values missing/NaN in the json stay NaN.

    :param metrics_path: metrics.json path.
    :return: flat metrics dictionary.
    """

    with open(metrics_path, 'r') as file:
        metrics = json.load(file)

    flat = {
        'AP50': metrics['ap50'],
        'RECALL': metrics['recall']['overall'],
    }

    for size_name, value in metrics['recall']['by_size'].items():
        flat['RECALL {}'.format(size_name.upper())] = value

    for category, value in metrics['tide']['percentages'].items():
        flat['TIDE % {}'.format(TIDE_LABELS.get(category, category.upper()))] = value

    return flat


def metrics_test_vs(experiments_with_results: list[dict],
                    metrics_test_vs_path: str = '') -> pd.DataFrame:
    """
    Save the metrics-test-vs.csv (one row for each experiment x evaluation set).

    :param experiments_with_results: experiments enriched with metrics.json path.
    :param metrics_test_vs_path: output CSV path. If empty, the dataframe is not saved.
    :return: metrics-test-vs dataframe.
    """

    metrics_rows = []

    for index, experiment in enumerate(experiments_with_results, start=1):
        metadata = get_experiment_metadata(experiment_name=experiment['experiment_name'])

        metrics_rows.append(
            {
                'N.': index,
                'DATASET': metadata.get('dataset', ''),
                'SPLIT': metadata.get('split', ''),
                'EVAL TYPE': experiment['eval_type'],
                'EVAL SET': experiment['eval_set'],
                'SEED': metadata.get('seed', ''),
                'EPOCH': metadata.get('ep', ''),
                'MODEL': metadata.get('model', ''),
                'GPU': metadata.get('GPU', ''),
                'SIGMA*': float(SIGMA_SUFFIX.search(experiment['eval_set']).group(1))
                if SIGMA_SUFFIX.search(experiment['eval_set']) else float('nan'),
                **read_metrics_json(metrics_path=experiment['metrics_test_path']),
            }
        )

    metrics_dataframe_vs = pd.DataFrame(metrics_rows)

    # save to csv
    if metrics_test_vs_path != '':
        metrics_dataframe_vs.to_csv(metrics_test_vs_path, index=False, encoding='utf-8-sig')

    return metrics_dataframe_vs
