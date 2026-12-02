import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

import torch
import json

from collections import defaultdict
from datetime import datetime
from PIL import Image
from ultralytics import settings

from net.device.get_GPU_name import get_GPU_name
from net.evaluation.ignore import filter_ignored
from net.evaluation.inference import run_inference
from net.evaluation.io import list_frames, save_predictions_raw, sequence_id, load_gt, load_ignore
from net.evaluation.matching import compute_ap50, IOU_MATCH_THRESHOLD
from net.evaluation.metrics import aggregate_over_frames, summarize, OPERATING_POINT_CONFIDENCE
from net.evaluation.size_bins import load_size_bins
from net.initialization.ID.experimentID import experimentID
from net.initialization.init_synth import init_synth
from net.model.model import load_trained
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT, UAVDT_ROOT


def main():
    """ | =========================== |
        |      TEST SYNTH DETECTOR    |
        |        Adverse Weather      |
        | =========================== |

        Evaluate Detectors for Adverse-Weather synthetic condition
        - ignore-region-aware metrics

    """

    print("| =========================== |\n"
          "|      TEST SYNTH DETECTOR    |\n"
          "|        Adverse Weather      |\n"
          "| =========================== |\n")

    # ================== #
    # PARAMETERS-PARSING #
    # ================== #
    parser = parameters()

    # ======== #
    # SETTINGS #
    # ======== #
    # change dataset_dir settings
    settings.update({"datasets_dir": UAVDT_ROOT + "/frameworks/ultralytics/train-daylight-car-stride5/synthetic/{}".format(parser.synthetic_test_split)})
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
    path = init_synth(parser=parser,
                      experiment_ID=experiment_ID)
    print("Experiment folder: {}".format(path["experiment"]))

    print("Images: {}".format(path["images"]))
    print("Labels: {}".format(path["labels"]))
    print("Ignore: {}".format(path["ignore"]))
    print("Output: {}".format(path["output"]))

    # ======== #
    # DETECTOR #
    # ======== #
    print("\n---------"
          "\nDETECTOR:"
          "\n---------")
    net = load_trained(parser=parser,
                       path_weights=path["weights"])
    print("Detector: {} weights loaded".format(parser.model))

    # ========= #
    # INFERENCE #
    # ========= #
    print("\n----------"
          "\nINFERENCE:"
          "\n----------")
    frames = list_frames(path["images"])
    if not frames:
        raise FileNotFoundError("no images found in '{}'".format(path["images"]))
    # frames = frames[:100]
    print("Frames: {}".format(len(frames)))

    predictions_raw = run_inference(net=net, frames=frames, image_size=parser.image_size)

    path_predictions_raw = os.path.join(path["output"], "predictions_raw.json")
    save_predictions_raw(path_predictions_raw, predictions_raw)
    print("Raw predictions saved: {}".format(path_predictions_raw))

    # ============================== #
    # IGNORE-REGION-AWARE FILTERING  #
    # ============================== #
    print("\n-----------------"
          "\nIGNORE FILTERING:"
          "\n-----------------")
    detections_by_frame = {}
    gt_by_frame = {}
    frames_by_sequence = defaultdict(list)
    detections_removed, detections_total = 0, 0
    gt_removed, gt_total = 0, 0

    for frame_id, image_path in frames:
        frames_by_sequence[sequence_id(frame_id)].append(frame_id)

        with Image.open(image_path) as img:
            img_size = img.size  # (width, height)

        gt_boxes = load_gt(path["labels"], frame_id, img_size)
        ignore_regions = load_ignore(path["ignore"], frame_id)
        raw_dets = predictions_raw.get(frame_id, [])

        kept_dets, n_removed_dets = filter_ignored(raw_dets, ignore_regions, get_box=lambda d: d["box"])
        kept_gt, n_removed_gt = filter_ignored(gt_boxes, ignore_regions)

        detections_by_frame[frame_id] = kept_dets
        gt_by_frame[frame_id] = kept_gt

        detections_total += len(raw_dets)
        detections_removed += n_removed_dets
        gt_total += len(gt_boxes)
        gt_removed += n_removed_gt

    print("Detections: {} total, {} removed by ignore".format(detections_total, detections_removed))
    print("GT: {} total, {} removed by ignore".format(gt_total, gt_removed))

    # ======= #
    # METRICS #
    # ======= #
    print("\n--------"
          "\nMETRICS:"
          "\n--------")
    all_frame_ids = [frame_id for frame_id, _ in frames]

    all_detections_flat = [{"frame": frame_id, "box": d["box"], "score": d["score"]}
                           for frame_id in all_frame_ids for d in detections_by_frame[frame_id]]
    ap50 = compute_ap50(all_detections_flat, gt_by_frame)
    print("AP50: {}".format(ap50))

    size_bins = load_size_bins()
    aggregated = aggregate_over_frames(all_frame_ids, detections_by_frame, gt_by_frame, size_bins)
    summary = summarize(aggregated)
    print("Recall (overall): {}".format(summary["recall_overall"]))
    print("TIDE percentages: {}".format(summary["tide_percentages"]))

    path_background_fp = os.path.join(path["output"], "background_fp_scores.json")
    with open(path_background_fp, "w") as file:
        json.dump(aggregated["background_fp_scores"], file)
    print("Background FP scores saved: {}".format(path_background_fp))

    # ======== #
    # METRICS  #
    # ======== #
    metrics = {
        "experiment_id": experiment_ID,
        "model": parser.model,
        "dataset": parser.dataset,
        "train_split": parser.split,
        "synthetic_test_split": parser.synthetic_test_split,
        "weights_path": path["weights"],
        "image_size": parser.image_size,
        "num_frames": len(frames),
        "num_sequences": len(frames_by_sequence),
        "operating_point": {"confidence": OPERATING_POINT_CONFIDENCE, "iou_match": IOU_MATCH_THRESHOLD},
        "ignore_filtering": {
            "detections_total_raw": detections_total,
            "detections_removed": detections_removed,
            "gt_total_raw": gt_total,
            "gt_removed": gt_removed,
        },
        "ap50": ap50,
        "tide": {
            "counts": summary["tide_counts"],
            "percentages": summary["tide_percentages"],
        },
        "recall": {
            "overall": summary["recall_overall"],
            "n_gt_overall": summary["n_gt_overall"],
            "by_size": summary["recall_by_size"],
            "n_gt_by_size": summary["n_gt_by_size"],
        },
        "background_fp_scores_file": "background_fp_scores.json",
        "predictions_raw_file": "predictions_raw.json",
        "timestamp": datetime.now().isoformat(),
    }

    path_metrics = os.path.join(path["output"], "metrics.json")
    with open(path_metrics, "w") as file:
        json.dump(metrics, file, indent=2)
    print("\nMetrics saved: {}".format(path_metrics))


if __name__ == "__main__":
    main()
