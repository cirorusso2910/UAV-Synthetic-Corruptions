import argparse

from net.device.get_GPU_name import get_GPU_name


def experimentID(parser: argparse.Namespace) -> str:
    """
    Get experiment-ID

    :param parser: parser of parameters-parsing
    :return: experiment-ID
    """

    # detector readable name (mirrors the detector registry: yolo11s, yolo26s, yolo11l, yolo26l, rtdetr-l)
    detector_name = {
        "yolo11s": "YOLO11",
        "yolo26s": "YOLO26",
        "yolo11l": "YOLO11",
        "yolo26l": "YOLO26",
        "rtdetr-l": "RT-DETR",
    }[parser.model]

    # GPU name
    GPU_name = get_GPU_name()

    # dataset name
    dataset_name = parser.dataset + "-synth-augmented" if parser.do_dataset_synth_augmentation else parser.dataset
    if parser.do_dataset_synth_augmentation_night:
        dataset_name = parser.dataset + "-synth-augmented-night"
    elif parser.do_dataset_synth_augmentation_fog:
        dataset_name = parser.dataset + "-synth-augmented-fog"

    # only deliberately-varied fields go in the ID (optimizer/lr/batch stay in manifest.json)
    experiment_ID = "{}|dataset={}|split={}|seed={}|ep={}|model={}|GPU={}".format(detector_name,
                                                                                  dataset_name,
                                                                                  parser.split,
                                                                                  parser.seed,
                                                                                  parser.epochs,
                                                                                  parser.model,
                                                                                  GPU_name)

    return experiment_ID
