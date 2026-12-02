import pandas as pd

from net.metrics.vs.comparison_vs import COMPARISON_METADATA_COLUMNS, DIFF_SUFFIXES, PAPER_DIFF_COLUMNS

# runs differing only by SEED belong to the same configuration
GROUP_COLUMNS = [column for column in COMPARISON_METADATA_COLUMNS if column != 'SEED']


def _mean_std(values: pd.Series, decimals: int) -> str:
    """ 'mean ± std' (sample std, ddof=1; 0 for a single run) """
    std = values.std(ddof=1) if len(values) > 1 else 0.0
    return "{:.{d}f} ± {:.{d}f}".format(values.mean(), std, d=decimals)


def comparison_aggregate_vs(comparison_dataframe_vs: pd.DataFrame,
                            comparison_aggregate_vs_path: str = '') -> pd.DataFrame:
    """
    Aggregate the comparison-vs dataframe over seeds.

    Rows with the same configuration (all metadata but SEED) are grouped:
    - value columns       -> 'mean ± std'
    - difference columns  -> 'mean ± std (k/N)', k = seeds whose bootstrap CI95 excludes 0, N = seeds
      (per-seed CI LOW / CI HIGH / SIG columns are summarised by k/N and not repeated)
    - SIGN <paper diff>   -> '+a/-b': seeds with real - synth > 0 / < 0
    Column order: paper columns first (as in comparison_vs), then the others, then SIGN columns.
    TIDE % columns use 2 decimals, the others 3.

    :param comparison_dataframe_vs: dataframe returned by comparison_vs (one row per seed x condition).
    :param comparison_aggregate_vs_path: output CSV path. If empty, the dataframe is not saved.
    :return: aggregated dataframe.
    """

    if comparison_dataframe_vs.empty:
        print("No experiments with comparison: nothing to aggregate.")
        return comparison_dataframe_vs

    dataframe = comparison_dataframe_vs.copy()

    # difference columns = columns with a SIG companion; value columns = the rest (no CI / SIG companions)
    diff_columns = [column for column in dataframe.columns if column + ' SIG' in dataframe.columns]
    companion_columns = [column + suffix for column in diff_columns for suffix in DIFF_SUFFIXES]
    value_columns = [column for column in dataframe.columns
                     if column not in ['N.'] + COMPARISON_METADATA_COLUMNS + companion_columns]

    # first-appearance order (sort=False), keep empty metadata values (dropna=False)
    grouped = dataframe.groupby(GROUP_COLUMNS, sort=False, dropna=False)

    rows = []
    for group_index, (group_key, group) in enumerate(grouped, start=1):
        row = {'N.': group_index}
        row.update(dict(zip(GROUP_COLUMNS, group_key)))
        row['RUNS'] = len(group)
        row['SEEDS'] = ','.join(sorted(group['SEED'].astype(str), key=lambda seed: (len(seed), seed)))

        for column in value_columns:
            decimals = 2 if 'TIDE %' in column else 3
            if column in diff_columns:
                row[column] = "{} ({}/{})".format(_mean_std(group[column], decimals),
                                                  int(group[column + ' SIG'].sum()), len(group))
            else:
                row[column] = _mean_std(group[column], decimals)

        for column in PAPER_DIFF_COLUMNS:
            row['SIGN ' + column] = "+{}/-{}".format(int((group[column] > 0).sum()), int((group[column] < 0).sum()))

        rows.append(row)

    aggregate_dataframe = pd.DataFrame(rows)

    # save to csv
    if comparison_aggregate_vs_path != '':
        aggregate_dataframe.to_csv(comparison_aggregate_vs_path, index=False, encoding='utf-8-sig')

    return aggregate_dataframe
