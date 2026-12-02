import json

import pandas as pd

from net.metrics.vs.metrics_test_vs import TIDE_LABELS
from net.metrics.vs.utility.get_experiment_metadata import get_experiment_metadata

# columns identifying one run x condition
COMPARISON_METADATA_COLUMNS = ['DATASET', 'SPLIT', 'CONDITION', 'SEED', 'EPOCH', 'MODEL', 'GPU']

SIZE_NAMES = ('small', 'medium', 'large')

# suffixes of the columns attached to each difference (real - synth)
DIFF_SUFFIXES = (' CI LOW', ' CI HIGH', ' SIG')

# paper-table columns, in order (differences are real - synth)
PAPER_VALUE_COLUMNS = ['SIGMA*', 'AP50 REAL']
PAPER_DIFF_COLUMNS = (['Δ RECALL @0.25'] +
                      ['Δ TIDE % {} (MATCHED)'.format(label) for label in TIDE_LABELS.values()] +
                      ['Δ RECALL {} (MATCHED)'.format(size.upper()) for size in SIZE_NAMES])


def _add_diff(row: dict, name: str, entry: dict) -> None:
    """
    Add one difference (real - synth) with its bootstrap CI and significance flag.

    :param row: row being filled.
    :param name: column name of the difference.
    :param entry: {'diff', 'ci95_diff', 'significant'} as saved by Compare-Real-Synth.py.
    """
    row[name] = entry['diff']
    row[name + ' CI LOW'], row[name + ' CI HIGH'] = entry['ci95_diff']
    row[name + ' SIG'] = bool(entry['significant'])


def read_comparison_json(comparison_path: str, reanalysis_path: str) -> dict:
    """
    Flatten comparison/<condition>.json and reanalysis/<condition>.json into {column: value}.

    Paper columns first (PAPER_VALUE_COLUMNS, PAPER_DIFF_COLUMNS), then the remaining ones.
    All differences are real - synth.

    :param comparison_path: comparison json path (Compare-Real-Synth.py).
    :param reanalysis_path: reanalysis json path (Operating-Point-Reanalysis.py).
    :return: flat dictionary.
    """

    with open(comparison_path, 'r') as file:
        comparison = json.load(file)
    with open(reanalysis_path, 'r') as file:
        reanalysis = json.load(file)

    matched = comparison['tide_matched_recall']
    row = {}

    # --- paper columns ---
    row['SIGMA*'] = comparison['sigma_star']
    row['AP50 REAL'] = comparison['ap50_real']
    _add_diff(row, 'Δ RECALL @0.25', comparison['recall_overall'])
    for category, label in TIDE_LABELS.items():
        _add_diff(row, 'Δ TIDE % {} (MATCHED)'.format(label), matched['tide_percentages'][category])
    for size in SIZE_NAMES:
        _add_diff(row, 'Δ RECALL {} (MATCHED)'.format(size.upper()), comparison['recall_by_size_matched'][size])

    # --- other columns ---
    row['AP50 SYNTH'] = comparison['ap50_synth']
    row['RECALL REAL @0.25'] = comparison['recall_overall']['real']
    row['RECALL SYNTH @0.25'] = comparison['recall_overall']['synth']
    row['TAU*'] = reanalysis['tau_star']
    row['TAU* CI LOW'], row['TAU* CI HIGH'] = reanalysis['tau_star_ci95']
    row['RECALL SYNTH @TAU*'] = reanalysis['synth_recall_at_tau_star']
    for category, label in TIDE_LABELS.items():
        row['TIDE % {} REAL (MATCHED)'.format(label)] = matched['tide_percentages'][category]['real']
        row['TIDE % {} SYNTH (MATCHED)'.format(label)] = matched['tide_percentages'][category]['synth']
    for category, label in TIDE_LABELS.items():
        _add_diff(row, 'Δ TIDE % {} (@0.25)'.format(label), comparison['tide_percentages'][category])
    for category, label in TIDE_LABELS.items():
        _add_diff(row, 'Δ TIDE RATE {} (@0.25)'.format(label), comparison['tide_rates'][category])
    for category, label in TIDE_LABELS.items():
        _add_diff(row, 'Δ TIDE RATE {} (MATCHED)'.format(label), matched['tide_rates'][category])

    # synth-vs-synth null (split-half): scale of the differences expected from sequence sampling alone
    null = reanalysis['null_synth_vs_synth']
    row['NULL SD Δ RECALL @0.25'] = null['gap_fixed']['sd']
    for size in SIZE_NAMES:
        row['NULL SD Δ RECALL {}'.format(size.upper())] = null[size]['sd']

    return row


def comparison_vs(experiments_with_comparison: list[dict],
                  comparison_vs_path: str = '') -> pd.DataFrame:
    """
    Save the comparison-vs.csv (one row for each experiment x condition).

    :param experiments_with_comparison: experiments enriched with comparison/reanalysis paths.
    :param comparison_vs_path: output CSV path. If empty, the dataframe is not saved.
    :return: comparison-vs dataframe.
    """

    rows = []

    for index, experiment in enumerate(experiments_with_comparison, start=1):
        metadata = get_experiment_metadata(experiment_name=experiment['experiment_name'])

        rows.append(
            {
                'N.': index,
                'DATASET': metadata.get('dataset', ''),
                'SPLIT': metadata.get('split', ''),
                'CONDITION': experiment['condition'],
                'SEED': metadata.get('seed', ''),
                'EPOCH': metadata.get('ep', ''),
                'MODEL': metadata.get('model', ''),
                'GPU': metadata.get('GPU', ''),
                **read_comparison_json(comparison_path=experiment['comparison_path'],
                                       reanalysis_path=experiment['reanalysis_path']),
            }
        )

    comparison_dataframe_vs = pd.DataFrame(rows)

    # save to csv
    if comparison_vs_path != '':
        comparison_dataframe_vs.to_csv(comparison_vs_path, index=False, encoding='utf-8-sig')

    return comparison_dataframe_vs
