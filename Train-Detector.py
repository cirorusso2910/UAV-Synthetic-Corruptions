import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
from ultralytics import RTDETR, settings

from net.augmentation.synth_augmentation import (SynthDetectionTrainer, SynthRTDETRTrainer,
                                                 policy_summary)
from net.device.get_GPU_name import get_GPU_name
from net.initialization.ID.experimentID import experimentID
from net.initialization.init import init
from net.manifest.manifest import manifest
from net.model.model import DETECTORS, model
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT, UAVDT_ROOT


def main():
    """ | ======================== |
        |      TRAIN DETECTOR      |
        |     Adverse Weather      |
        | ======================== |

        Fine-Tuning Detectors for Adverse-Weather condition

    """

    print("| ======================== |\n"
          "|      TRAIN DETECTOR      |\n"
          "|     Adverse Weather      |\n"
          "| ======================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    # command line parameter parsing
    parser = parameters()

    # ======== #
    # SETTINGS #
    # ======== #
    # change dataset_dir settings
    settings.update({"datasets_dir": UAVDT_ROOT + "/frameworks/ultralytics/train-daylight-car-stride5"})
    # change settings runs_dir
    settings.update({"runs_dir": PROJECT_ROOT + "/experiments"})

    # ====== #
    # DEVICE #
    # ====== #
    print("\n-------"
          "\nDEVICE:"
          "\n-------")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # cuda:ID -> run on GPU #ID
    torch.set_num_threads(32)
    GPU_name = get_GPU_name()
    print("GPU device name: {}".format(GPU_name))

    # ============= #
    # EXPERIMENT-ID #
    # ============= #
    print("\n--------------"
          "\nEXPERIMENT-ID:"
          "\n--------------")
    experiment_ID = experimentID(parser=parser)
    print(experiment_ID)

    # ============== #
    # INITIALIZATION #
    # ============== #
    print("\n---------------"
          "\nINITIALIZATION:"
          "\n---------------")
    path = init(parser=parser,
                experiment_ID=experiment_ID)
    print("Experiment folder: {}".format(path["experiment"]))

    # ======== #
    # DETECTOR #
    # ======== #
    print("\n---------"
          "\nDETECTOR:"
          "\n---------")
    net = model(parser=parser)
    print("Detector: {}".format(parser.model))

    # ======== #
    # TRAINING #
    # ======== #
    print("\n--------"
          "\nTRAINING:"
          "\n--------")

    # RT-DETR's deformable attention (F.grid_sample) has no deterministic CUDA backward:
    # deterministic=True would break it. YOLO gets standard deterministic training.
    is_rtdetr = DETECTORS[parser.model]["loader"] is RTDETR
    deterministic = not is_rtdetr

    # synthetic augmentation (train only): custom trainer swaps the train dataset class;
    # flag off -> no extra kwarg, training identical to baseline
    extra = {}
    synth_condition = ("both" if parser.do_dataset_synth_augmentation else
                       "night" if parser.do_dataset_synth_augmentation_night else
                       "fog" if parser.do_dataset_synth_augmentation_fog else None)
    if synth_condition is not None:
        print(policy_summary(seed=parser.seed, condition=synth_condition))
        extra["trainer"] = SynthRTDETRTrainer if is_rtdetr else SynthDetectionTrainer
        extra["trainer"].synth_condition = synth_condition
    else:
        print("Synthetic augmentation: OFF (baseline)")

    results = net.train(data=path["data_yaml"],
                        imgsz=parser.image_size,
                        epochs=parser.epochs,
                        patience=parser.patience,
                        batch=parser.batch,
                        seed=parser.seed,
                        cache='ram',
                        deterministic=deterministic,
                        project=os.path.dirname(path["experiment"]),
                        name=os.path.basename(path["experiment"]),
                        exist_ok=True,
                        **extra)

    # ======== #
    # MANIFEST #
    # ======== #
    print("\n--------"
          "\nMANIFEST:"
          "\n--------")
    manifest(parser=parser,
             experiment_ID=experiment_ID,
             path=path,
             net=net,
             results=results,
             GPU_name=GPU_name)
    print("Manifest: {}".format(os.path.join(path["experiment"], "manifest.json")))


if __name__ == "__main__":
    main()
