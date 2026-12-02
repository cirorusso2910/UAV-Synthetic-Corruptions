import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import json

import cv2

from datetime import datetime
from tqdm import tqdm

from net.device.get_GPU_name import get_GPU_name
from net.evaluation.io import list_frames
from net.initialization.ID.experimentID import experimentID
from net.initialization.init import init
from net.model.model import DETECTORS
from net.parameters.parameters import parameters
from net.synthesis.corruptions import CORRUPTION_FN, CONDITION_CORRUPTION, CORRUPTION_PARAMS, \
    CORRUPTION_PARAMS_VERSION, make_rng


def main():
    """ | ======================== |
        |    GENERATE SYNTHETIC    |
        |     Adverse Weather      |
        | ======================== |

        Generate the final synthetic-corruption set for one detector and
        one condition. Labels/ignore are reused via symlink.

    """

    print("| ======================== |\n"
          "|    GENERATE SYNTHETIC    |\n"
          "|     Adverse Weather      |\n"
          "| ======================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    parser = parameters()
    if parser.condition is None:
        raise ValueError("--condition is required (choices: night, fog)")
    # daylight-ref is always the corruption source, regardless of --condition
    parser.test_split = "test-daylight"

    corruption_type = CONDITION_CORRUPTION[parser.condition]
    corruption_fn = CORRUPTION_FN[corruption_type]

    # ====== #
    # DEVICE #
    # ====== #
    print("\n-------"
          "\nDEVICE:"
          "\n-------")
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
    path = init(parser=parser, experiment_ID=experiment_ID)
    print("Experiment folder: {}".format(path["experiment"]))
    print("Images: {}".format(path["images"]))
    print("Labels: {}".format(path["labels"]))
    print("Ignore: {}".format(path["ignore"]))

    # ================================== #
    # MANIFEST CONFIRMATION (all vs GPU) #
    # ================================== #
    # the folder match on experiment_ID is cross-checked against manifest.json:
    # confirm the trained run's actual seed/epochs/dataset/split/model, everything except GPU
    # (seed here is the training seed; the corruption noise uses the calibration's noise_seed)
    print("\n----------------------"
          "\nMANIFEST CONFIRMATION:"
          "\n----------------------")
    path_manifest = os.path.join(path["experiment"], "manifest.json")
    if not os.path.isfile(path_manifest):
        raise FileNotFoundError("manifest not found: '{}' (train the detector first)".format(path_manifest))
    with open(path_manifest, "r") as file:
        manifest = json.load(file)

    detector_name = DETECTORS[parser.model]["name"]
    mismatches = []
    if manifest.get("dataset") != parser.dataset:
        mismatches.append("dataset: manifest={} vs requested={}".format(manifest.get("dataset"), parser.dataset))
    if manifest.get("split") != parser.split:
        mismatches.append("split: manifest={} vs requested={}".format(manifest.get("split"), parser.split))
    if manifest.get("detector") != detector_name:
        mismatches.append("model: manifest={} vs requested={}".format(manifest.get("detector"), detector_name))
    if manifest.get("epochs_requested") != parser.epochs:
        mismatches.append("epochs: manifest={} vs requested={}".format(manifest.get("epochs_requested"), parser.epochs))
    if manifest.get("seed") != parser.seed:
        mismatches.append("seed: manifest={} vs requested={}".format(manifest.get("seed"), parser.seed))
    if mismatches:
        raise ValueError("manifest at '{}' does not match requested run (GPU excluded):\n  {}"
                         .format(path_manifest, "\n  ".join(mismatches)))
    print("Manifest confirmed: dataset/split/model/epochs/seed match (GPU excluded)")

    # =========== #
    # CALIBRATION #
    # =========== #
    print("\n------------"
          "\nCALIBRATION:"
          "\n------------")
    path_calibration = os.path.join(path["experiment"], "calibration", "calibration_{}.json".format(parser.condition))
    if not os.path.isfile(path_calibration):
        raise FileNotFoundError("calibration not found: '{}' (run Calibrate-Severity.py --condition={} first)"
                                .format(path_calibration, parser.condition))
    with open(path_calibration, "r") as file:
        calibration = json.load(file)

    sigma_star = calibration["sigma_star"]
    calib_corruption_type = calibration["corruption_type"]
    calib_noise_seed = calibration["noise_seed"]
    calib_params_version = calibration["corruption_params_version"]
    calib_params = calibration["corruption_params"]

    if calib_corruption_type != corruption_type:
        raise ValueError("calibration corruption_type mismatch: calibration={} vs expected={}"
                         .format(calib_corruption_type, corruption_type))
    if calib_params_version != CORRUPTION_PARAMS_VERSION or calib_params != CORRUPTION_PARAMS[corruption_type]:
        raise ValueError("corruption module parameters changed since calibration -- sigma* at '{}' is no longer "
                         "reproducible (calibration version={}, current version={}); recalibrate."
                         .format(path_calibration, calib_params_version, CORRUPTION_PARAMS_VERSION))

    print("sigma* = {:.4f} | corruption_type = {} | noise_seed = {}".format(sigma_star, corruption_type, calib_noise_seed))
    print("Calibration file: {}".format(path_calibration))

    # ============ #
    # DAYLIGHT-REF #
    # ============ #
    print("\n-------------"
          "\nDAYLIGHT-REF:"
          "\n-------------")
    frames = list_frames(path["images"])
    if not frames:
        raise FileNotFoundError("no images found in '{}'".format(path["images"]))
    print("Daylight-ref frames (full): {}".format(len(frames)))

    # ====== #
    # OUTPUT #
    # ====== #
    print("\n-------"
          "\nOUTPUT:"
          "\n-------")
    dataset_root = os.path.dirname(os.path.dirname(path["images"]))
    sigma_tag = "s{:.3f}".format(sigma_star)
    set_name = "{}-{}-{}".format(parser.model, parser.condition, sigma_tag)
    path_set = os.path.join(dataset_root, "synthetic", set_name)

    if os.path.exists(path_set):
        raise FileExistsError("output set already exists: '{}' (a generated set is immutable; remove it by hand "
                              "to regenerate)".format(path_set))

    path_set_images = os.path.join(path_set, "images")
    path_set_labels = os.path.join(path_set, "labels")
    path_set_ignore = os.path.join(path_set, "ignore")
    os.makedirs(path_set_images, exist_ok=False)

    # -------------- #
    # LABELS SYMLINK #
    # -------------- #
    os.symlink(path["labels"], path_set_labels, target_is_directory=True)
    if not (os.path.islink(path_set_labels) and os.path.isdir(path_set_labels)):
        raise OSError("labels symlink at '{}' does not resolve to a directory -- symlinks may not be supported "
                      "on this filesystem".format(path_set_labels))
    print("Labels symlink: {} -> {}".format(path_set_labels, path["labels"]))

    # optional, for symmetry only (ignore/ does not go through Ultralytics)
    os.symlink(path["ignore"], path_set_ignore, target_is_directory=True)
    print("Ignore symlink: {} -> {}".format(path_set_ignore, path["ignore"]))

    # ===================== #
    # CORRUPTION GENERATION #
    # ===================== #
    print("\n----------------------"
          "\nCORRUPTION GENERATION:"
          "\n----------------------")
    num_generated = 0
    for frame_id, image_path in tqdm(frames, total=len(frames), desc="Generating (sigma={:.4f})".format(sigma_star)):
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError("could not read image '{}'".format(image_path))

        if corruption_type == "low_light":
            rng = make_rng(calib_noise_seed, frame_id)
            corrupted = corruption_fn(image, sigma_star, rng)
        else:
            corrupted = corruption_fn(image, sigma_star)

        basename = os.path.splitext(os.path.basename(image_path))[0] + ".png"
        path_out_image = os.path.join(path_set_images, basename)
        if not cv2.imwrite(path_out_image, corrupted):
            raise IOError("failed to write corrupted image '{}'".format(path_out_image))
        num_generated += 1

    print("Images generated: {}".format(num_generated))

    # =================== #
    # GENERATION MANIFEST #
    # =================== #
    generation_manifest = {
        "model": parser.model,
        "condition": parser.condition,
        "corruption_type": corruption_type,
        "sigma_star": sigma_star,
        "noise_seed": calib_noise_seed,
        "corruption_params_version": calib_params_version,
        "corruption_params": calib_params,
        "num_images_generated": num_generated,
        "daylight_ref_images_path": path["images"],
        "calibration_file": path_calibration,
        "experiment_id": experiment_ID,
        "timestamp": datetime.now().isoformat(),
    }
    path_generation_manifest = os.path.join(path_set, "generation_manifest.json")
    with open(path_generation_manifest, "w") as file:
        json.dump(generation_manifest, file, indent=2)
    print("Generation manifest saved: {}".format(path_generation_manifest))

    # ====== #
    # REPORT #
    # ====== #
    print("\n-------"
          "\nREPORT:"
          "\n-------")
    print("sigma* used: {:.4f} | corruption: {}".format(sigma_star, corruption_type))
    print("Images generated: {}".format(num_generated))
    print("Labels symlink: OK ({} -> {})".format(path_set_labels, path["labels"]))
    print("Output set: {}".format(path_set))


if __name__ == "__main__":
    main()
