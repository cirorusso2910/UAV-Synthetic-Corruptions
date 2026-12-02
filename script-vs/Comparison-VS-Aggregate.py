import os

from net.metrics.vs.comparison_aggregate_vs import comparison_aggregate_vs
from net.metrics.vs.comparison_vs import comparison_vs
from net.metrics.vs.read_comparison_experiments import read_comparison_experiments
from net.metrics.vs.read_experiments import read_experiments
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT


def main():
    """
        | ---------------------------- |
        | COMPARISON VS | AGGREGATE    |
        | ---------------------------- |

        Collect the real-vs-synthetic comparisons of all experiments
        (<experiment>/comparison/<condition>.json from Compare-Real-Synth.py and
        <experiment>/reanalysis/<condition>.json from Operating-Point-Reanalysis.py)
        with train split == --split and save in: /doc/experiments-metrics
        - comparison.csv:           one row for each experiment x condition (per seed, with CI95 and SIG)
        - comparison-aggregate.csv: runs differing only by seed aggregated ('mean ± std (k/N)')
        (--split is added to the csv filenames). No bootstrap is recomputed: CPU only, seconds.

    """

    print("| ------------------------ |\n"
          "| COMPARISON VS AGGREGATE  |\n"
          "| ------------------------ |\n")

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

    # comparison.csv / comparison-aggregate.csv
    split_ID = "|split={}".format(parser.split)
    comparison_vs_filename = "Adverse-Weather|dataset={}{}|comparison.csv".format(parser.dataset, split_ID)
    comparison_aggregate_vs_filename = "Adverse-Weather|dataset={}{}|comparison-aggregate.csv".format(parser.dataset, split_ID)
    comparison_vs_path = os.path.join(output_dir, comparison_vs_filename)
    comparison_aggregate_vs_path = os.path.join(output_dir, comparison_aggregate_vs_filename)
    os.makedirs(output_dir, exist_ok=True)

    # ----------- #
    # EXPERIMENTS #
    # ----------- #
    experiments = read_experiments()
    print("Number of experiments: {}".format(len(experiments)))

    experiments_with_comparison = read_comparison_experiments(experiments=experiments,
                                                              split=parser.split)
    print("Number of comparisons (experiment x condition): {}".format(len(experiments_with_comparison)))

    # ------------- #
    # COMPARISON-VS #
    # ------------- #
    comparison_dataframe_vs = comparison_vs(experiments_with_comparison=experiments_with_comparison,
                                            comparison_vs_path=comparison_vs_path)

    # ----------------------- #
    # COMPARISON-AGGREGATE-VS #
    # ----------------------- #
    aggregate_dataframe = comparison_aggregate_vs(comparison_dataframe_vs=comparison_dataframe_vs,
                                                  comparison_aggregate_vs_path=comparison_aggregate_vs_path)
    print("Number of configurations: {}".format(len(aggregate_dataframe)))

    print("\nSaved:\n  {}\n  {}".format(comparison_vs_path, comparison_aggregate_vs_path))


if __name__ == '__main__':
    main()
