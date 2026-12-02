import os

from net.metrics.vs.metrics_test_aggregate_vs import metrics_test_aggregate_vs
from net.metrics.vs.metrics_test_vs import metrics_test_vs
from net.metrics.vs.read_experiments import read_experiments
from net.metrics.vs.read_test_experiments import read_test_experiments
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT


def main():
    """
        | --------------------------- |
        | METRICS TEST VS | AGGREGATE |
        | --------------------------- |

        Same as Metrics-Test-VS, but runs with the same configuration
        and different seeds are aggregated: mean and std (over seeds) of each metric.
        Collect metrics.json of all experiments (real: <experiment>/test/<test_split>/,
        synthetic: <experiment>/test-synthetic/<set>/) with train split == --split
        and save all results in: /doc/experiments-metrics
        (one row for each experiment x evaluation set; --split is added to the csv filename).

    """

    print("| ------------------------- |\n"
          "| METRICS TEST VS AGGREGATE |\n"
          "| ------------------------- |\n")

    # ------------------ #
    # PARAMETERS-PARSING #
    # ------------------ #
    # command line parameter parsing
    parser = parameters()

    # -------------- #
    # INITIALIZATION #
    # -------------- #
    # output folder
    output_dir = PROJECT_ROOT + "/doc/experiments-metrics"

    # metrics-test-aggregate.csv
    split_ID = "|split={}".format(parser.split)
    metrics_test_aggregate_vs_filename = "Adverse-Weather|dataset={}{}|metrics-test-aggregate.csv".format(parser.dataset, split_ID)
    metrics_test_aggregate_vs_path = os.path.join(output_dir, metrics_test_aggregate_vs_filename)
    os.makedirs(os.path.dirname(metrics_test_aggregate_vs_path), exist_ok=True)

    # ----------- #
    # EXPERIMENTS #
    # ----------- #
    experiments = read_experiments()
    print("Number of experiments: {}".format(len(experiments)))

    experiments_with_results = read_test_experiments(experiments=experiments,
                                                     split=parser.split)

    # --------------- #
    # METRICS-TEST-VS #
    # --------------- #
    metrics_dataframe_vs = metrics_test_vs(experiments_with_results=experiments_with_results)

    # -------------------------- #
    # METRICS-TEST-AGGREGATE-VS  #
    # -------------------------- #
    metrics_test_aggregate_vs(metrics_dataframe_vs=metrics_dataframe_vs,
                              metrics_test_aggregate_vs_path=metrics_test_aggregate_vs_path)


if __name__ == '__main__':
    main()
