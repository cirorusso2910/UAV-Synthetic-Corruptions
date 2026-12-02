import pandas as pd

from net.metrics.vs.metrics_test_vs import METADATA_COLUMNS, SIGMA_SUFFIX

# runs differing only by SEED belong to the same configuration
GROUP_COLUMNS = [column for column in METADATA_COLUMNS if column != 'SEED']


def metrics_test_aggregate_vs(metrics_dataframe_vs: pd.DataFrame,
                              metrics_test_aggregate_vs_path: str = '') -> pd.DataFrame:
    """
    Aggregate the metrics-test-vs dataframe over seeds.

    Rows with the same configuration (all columns but SEED) are grouped:
    each metric is reported as 'mean ± std' (sample std, ddof=1; 0 for a single run).

    :param metrics_dataframe_vs: dataframe returned by metrics_test_vs (one row per seed).
    :param metrics_test_aggregate_vs_path: output CSV path. If empty, the dataframe is not saved.
    :return: aggregated dataframe.
    """

    if metrics_dataframe_vs.empty:
        print("No experiments with metrics: nothing to aggregate.")
        return metrics_dataframe_vs

    dataframe = metrics_dataframe_vs.copy()

    # synthetic sets differ per seed only by sigma* (per-seed calibration): drop it from the eval set
    # so that seeds are grouped together; sigma* itself is aggregated as the SIGMA* metric column
    dataframe['EVAL SET'] = dataframe['EVAL SET'].str.replace(SIGMA_SUFFIX, '', regex=True)

    # metrics = every column that is neither index nor metadata
    metric_columns = [column for column in dataframe.columns if column not in ['N.'] + METADATA_COLUMNS]
    for column in metric_columns:
        dataframe[column] = pd.to_numeric(dataframe[column], errors='coerce')

    # first-appearance order (sort=False), keep empty metadata values (dropna=False)
    grouped = dataframe.groupby(GROUP_COLUMNS, sort=False, dropna=False)

    rows = []
    for group_index, (group_key, group) in enumerate(grouped, start=1):
        row = {'N.': group_index}
        row.update(dict(zip(GROUP_COLUMNS, group_key)))
        row['RUNS'] = len(group)
        row['SEEDS'] = ','.join(sorted(group['SEED'].astype(str), key=lambda seed: (len(seed), seed)))
        for column in metric_columns:
            if group[column].isna().all():  # e.g. SIGMA* on real eval sets
                row[column] = ''
                continue
            std = group[column].std(ddof=1) if len(group) > 1 else 0.0
            row[column] = "{:.3f} ± {:.3f}".format(group[column].mean(), std)
        rows.append(row)

    aggregate_dataframe = pd.DataFrame(rows)

    # save to csv
    if metrics_test_aggregate_vs_path != '':
        aggregate_dataframe.to_csv(metrics_test_aggregate_vs_path, index=False, encoding='utf-8-sig')

    return aggregate_dataframe
