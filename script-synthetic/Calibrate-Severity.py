import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import json

import cv2
import torch

from datetime import datetime
from tqdm import tqdm
from ultralytics import settings

from net.device.get_GPU_name import get_GPU_name
from net.evaluation.ignore import filter_ignored
from net.evaluation.inference import run_inference_arrays
from net.evaluation.io import list_frames, load_gt, load_ignore
from net.evaluation.matching import compute_ap50
from net.initialization.ID.experimentID import experimentID
from net.initialization.init import init
from net.model.model import load_trained
from net.parameters.parameters import parameters
from net.synthesis.calibrate import calibrate_sigma
from net.synthesis.corruptions import CORRUPTION_FN, CONDITION_CORRUPTION, SIGMA_RANGE, CORRUPTION_PARAMS, \
    CORRUPTION_PARAMS_VERSION, make_rng
from net.paths import PROJECT_ROOT, UAVDT_ROOT

AP50_TOLERANCE = 0.005
MAX_ITER = 10


def main():
    """ | ======================== |
        |   CALIBRATE SEVERITY     |
        |     Adverse Weather      |
        | ======================== |

        Calibrate the synthetic-corruption severity sigma that aligns the daylight-ref's
        synthetic AP50 with the real AP50 of the target condition, for one detector.

    """

    print("| ======================== |\n"
          "|   CALIBRATE SEVERITY     |\n"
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
    sigma_min, sigma_max = SIGMA_RANGE[corruption_type]

    # ======== #
    # SETTINGS #
    # ======== #
    settings.update({"datasets_dir": UAVDT_ROOT + "/frameworks/ultralytics/train-daylight-car-stride5"})
    settings.update({"runs_dir": PROJECT_ROOT + "/experiments"})

    # ====== #
    # DEVICE #
    # ====== #
    print("\n-------"
          "\nDEVICE:"
          "\n-------")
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
    path = init(parser=parser, experiment_ID=experiment_ID)
    print("Experiment folder: {}".format(path["experiment"]))
    print("Images: {}".format(path["images"]))
    print("Labels: {}".format(path["labels"]))
    print("Ignore: {}".format(path["ignore"]))

    # ================ #
    # AP50 REAL TARGET #
    # ================ #
    print("\n-----------------"
          "\nAP50 REAL TARGET:"
          "\n-----------------")
    path_metrics_real = os.path.join(path["experiment"], "test", "test-{}".format(parser.condition), "metrics.json")
    if not os.path.isfile(path_metrics_real):
        raise FileNotFoundError("real metrics not found: '{}' (run Test-Detector.py --test_split=test-{} first)"
                                .format(path_metrics_real, parser.condition))
    with open(path_metrics_real, "r") as file:
        metrics_real = json.load(file)
    ap50_real = metrics_real["ap50"]
    print("Condition: {} | corruption: {} | AP50_real: {:.4f}".format(parser.condition, corruption_type, ap50_real))

    # ============ #
    # DAYLIGHT-REF #
    # ============ #
    print("\n-------------"
          "\nDAYLIGHT-REF:"
          "\n-------------")
    frames = list_frames(path["images"])
    if not frames:
        raise FileNotFoundError("no images found in '{}'".format(path["images"]))
    num_frames_total = len(frames)

    if not (0 < parser.subset_fraction <= 1.0):
        raise ValueError("--subset_fraction must be in (0, 1], got {}".format(parser.subset_fraction))
    if parser.subset_fraction < 1.0:
        n_keep = max(1, round(num_frames_total * parser.subset_fraction))
        step = num_frames_total / n_keep
        frames = [frames[int(i * step)] for i in range(n_keep)]
    frame_ids = [frame_id for frame_id, _ in frames]
    print("Daylight-ref frames: {} total, {} used (subset_fraction={})"
          .format(num_frames_total, len(frame_ids), parser.subset_fraction))

    images_raw, gt_by_frame, ignore_by_frame = {}, {}, {}
    for frame_id, image_path in tqdm(frames, total=len(frames), desc="Loading daylight-ref"):
        image = cv2.imread(image_path)
        if image is None:
            raise FileNotFoundError("could not read image '{}'".format(image_path))
        img_height, img_width = image.shape[:2]

        ignore_regions = load_ignore(path["ignore"], frame_id)
        gt_boxes = load_gt(path["labels"], frame_id, (img_width, img_height))
        kept_gt, _ = filter_ignored(gt_boxes, ignore_regions)

        images_raw[frame_id] = image
        ignore_by_frame[frame_id] = ignore_regions
        gt_by_frame[frame_id] = kept_gt

    # ======== #
    # DETECTOR #
    # ======== #
    print("\n---------"
          "\nDETECTOR:"
          "\n---------")
    net = load_trained(parser=parser, path_weights=path["weights"])
    print("Detector: {} weights loaded".format(parser.model))

    # ================= #
    # SIGMA CALIBRATION #
    # ================= #
    print("\n-------------------"
          "\nSIGMA CALIBRATION:"
          "\n-------------------")
    print("Search range: [{}, {}] | tol: {} | max_iter: {}".format(sigma_min, sigma_max, AP50_TOLERANCE, MAX_ITER))

    def measure_ap50(sigma):
        corrupted_images = []
        for frame_id in tqdm(frame_ids, desc="Corrupting (sigma={:.4f})".format(sigma), leave=False):
            image = images_raw[frame_id]
            if corruption_type == "low_light":
                rng = make_rng(parser.analysis_seed, frame_id)
                corrupted_images.append(corruption_fn(image, sigma, rng))
            else:
                corrupted_images.append(corruption_fn(image, sigma))

        predictions_raw = run_inference_arrays(net=net, frame_ids=frame_ids, images=corrupted_images,
                                               image_size=parser.image_size,
                                               desc="Inference (sigma={:.4f})".format(sigma))

        all_detections_flat = []
        for frame_id in tqdm(frame_ids, desc="Scoring (sigma={:.4f})".format(sigma), leave=False):
            kept_dets, _ = filter_ignored(predictions_raw.get(frame_id, []), ignore_by_frame[frame_id],
                                          get_box=lambda d: d["box"])
            all_detections_flat.extend({"frame": frame_id, "box": d["box"], "score": d["score"]}
                                       for d in kept_dets)

        ap50_synth = compute_ap50(all_detections_flat, gt_by_frame)
        print("  sigma={:.4f} -> AP50_synth={:.4f} (target {:.4f})".format(sigma, ap50_synth, ap50_real))
        return ap50_synth

    result = calibrate_sigma(measure_ap50, sigma_min, sigma_max, ap50_real, tol=AP50_TOLERANCE, max_iter=MAX_ITER)

    if result["converged"]:
        print("\nConverged: sigma* = {:.4f} | AP50_synth = {:.4f} | gap = {:+.4f}"
              .format(result["sigma_star"], result["ap50_synth_achieved"], result["gap"]))
    else:
        print("\nNOT converged: closest sigma = {:.4f} | AP50_synth = {:.4f} | gap = {:+.4f}\n{}"
              .format(result["sigma_star"], result["ap50_synth_achieved"], result["gap"], result["note"]))

    # ====== #
    # OUTPUT #
    # ====== #
    print("\n-------"
          "\nOUTPUT:"
          "\n-------")
    calibration_dir = os.path.join(path["experiment"], "calibration")
    os.makedirs(calibration_dir, exist_ok=True)

    calibration = {
        "experiment_id": experiment_ID,
        "model": parser.model,
        "dataset": parser.dataset,
        "train_split": parser.split,
        "epochs": parser.epochs,
        "seed": parser.seed,
        "condition": parser.condition,
        "corruption_type": corruption_type,

        "sigma_star": result["sigma_star"],
        "ap50_real": ap50_real,
        "ap50_synth_achieved": result["ap50_synth_achieved"],
        "gap": result["gap"],
        "converged": result["converged"],
        "note": result["note"],

        "search": {
            "sigma_range": [sigma_min, sigma_max],
            "tol": AP50_TOLERANCE,
            "max_iter": MAX_ITER,
            "n_evaluations": len(result["iterations"]),
            "iterations": result["iterations"],
        },

        "daylight_ref": {
            "split": parser.test_split,
            "images_path": path["images"],
            "num_frames_total": num_frames_total,
            "num_frames_used": len(frame_ids),
            "subset_fraction": parser.subset_fraction,
        },

        "noise_seed": parser.analysis_seed,
        "corruption_params_version": CORRUPTION_PARAMS_VERSION,
        "corruption_params": CORRUPTION_PARAMS[corruption_type],

        "image_size": parser.image_size,
        "weights_path": path["weights"],
        "real_metrics_path": path_metrics_real,
        "gpu_name": GPU_name,
        "timestamp": datetime.now().isoformat(),
    }

    path_calibration = os.path.join(calibration_dir, "calibration_{}.json".format(parser.condition))
    with open(path_calibration, "w") as file:
        json.dump(calibration, file, indent=2)
    print("Calibration saved: {}".format(path_calibration))


if __name__ == "__main__":
    main()
