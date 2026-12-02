import argparse


def parameters() -> argparse.Namespace:
    """
    Definition of parameters-parsing for each execution mode

    :return: parser of parameters parsing
    """

    # parser
    parser = argparse.ArgumentParser(description='Argument Parser')

    parser.add_argument("--dataset",
                        type=str,
                        default="UAVDT",
                        help="dataset identifier")

    parser.add_argument("--split",
                        type=str,
                        default="train-daylight-car-stride5",
                        help="dataset-split configuration name")

    parser.add_argument("--test_split",
                        type=str,
                        default="test-daylight",
                        help="dataset-split test configuration name")

    parser.add_argument("--synthetic_test_split",
                        type=str,
                        default="test-daylight",
                        help="dataset-split synthetic test configuration name")

    parser.add_argument("--condition",
                        type=str,
                        default=None,
                        choices=["night", "fog"],
                        help="real target condition: night -> low-light corruption, fog -> fog corruption")

    parser.add_argument("--epochs",
                        type=int,
                        default=1,
                        help="number of training epochs")

    parser.add_argument("--model",
                        type=str,
                        default="yolo26s",
                        choices=["yolo11s", "yolo26s", "yolo11l", "yolo26l", "rtdetr-l"],
                        help="detector to fine-tune")

    parser.add_argument("--seed",
                        type=int,
                        default=0,
                        help="training seed: init, data order, online synth augmentation; part of the experiment-ID")

    parser.add_argument("--analysis_seed",
                        type=int,
                        default=0,
                        help="analysis seed: bootstrap resampling and synthetic-corruption noise; "
                             "kept fixed across training seeds")

    parser.add_argument("--image_size",
                        type=int,
                        default=1024,
                        help="training image size")

    parser.add_argument("--patience",
                        type=int,
                        default=10,
                        help="early stopping patience")

    parser.add_argument("--batch",
                        type=int,
                        default=16,
                        help="batch size")

    parser.add_argument("--threshold",
                        type=float,
                        default=0.25,
                        help="confidence threshold for detections")

    parser.add_argument("--subset_fraction",
                        type=float,
                        default=1.0,
                        help="Calibrate-Severity.py: fraction of the daylight-ref set to use, "
                             "evenly-spaced and deterministic (1.0 = full set, e.g. 0.05 for a "
                             "5%% smoke-test subset)")

    synth_augmentation = parser.add_mutually_exclusive_group()
    synth_augmentation.add_argument("--do_dataset_synth_augmentation",
                                    action="store_true",
                                    help="Train-Detector.py: on-the-fly synthetic night/fog augmentation of the TRAIN "
                                         "set only (fixed policy, see net/augmentation/synth_augmentation.py); "
                                         "off = baseline")
    synth_augmentation.add_argument("--do_dataset_synth_augmentation_night",
                                    action="store_true",
                                    help="ablation: as --do_dataset_synth_augmentation but night only (p=0.25)")
    synth_augmentation.add_argument("--do_dataset_synth_augmentation_fog",
                                    action="store_true",
                                    help="ablation: as --do_dataset_synth_augmentation but fog only (p=0.25)")

    parser = parser.parse_args()

    return parser
