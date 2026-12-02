import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from collections import defaultdict

import cv2
from tqdm import tqdm
from ultralytics import settings

from net.colors.colors import COLOR_GT_BGR, COLOR_IGNORE_BGR, DET_CATEGORY_COLOR_BGR, DET_CATEGORY_LABEL
from net.evaluation.io import list_frames, load_gt, load_ignore, load_predictions_raw, sequence_id
from net.evaluation.matching import classify_frame_detections, iou_xywh
from net.initialization.ID.experimentID import experimentID
from net.initialization.init_synth import init_synth
from net.output.draw_rect import draw_rect
from net.parameters.parameters import parameters
from net.paths import PROJECT_ROOT, UAVDT_ROOT


def main():
    """ | =========================== |
        |  SAVE SYNTH TEST RESULTS    |
        |        Adverse Weather      |
        | =========================== |

        Save all frame per sequence (synthetic split).

    """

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

    if not os.path.isfile(path["predictions_raw"]):
        raise FileNotFoundError("predictions not found: '{}'".format(path["predictions_raw"]))
    predictions_raw = load_predictions_raw(path["predictions_raw"])

    # ----------- #
    # TEST FRAMES #
    # ----------- #
    frames = list_frames(path["images"])

    # ------------------ #
    # GROUP BY SEQUENCE   #
    # ------------------ #
    # sequence-id from the UAVDT frame-name convention (net.evaluation.io.sequence_id)
    # -- same grouping the evaluation resamples over
    frames_by_sequence = defaultdict(list)
    for frame_id, image_path in frames:
        frames_by_sequence[sequence_id(frame_id)].append((frame_id, image_path))

    # -------------------------- #
    # DRAW AND SAVE PER SEQUENCE #
    # -------------------------- #
    # experiment/output/<synthetic-test-split>/<sequence-id>/<frame-id>.jpg
    n_saved = 0
    for sequence, sequence_frames in tqdm(frames_by_sequence.items(), desc="Sequences", unit="seq"):
        path_sequence = os.path.join(path["experiment"], "output", parser.synthetic_test_split, sequence)
        os.makedirs(path_sequence, exist_ok=True)

        for frame_id, image_path in sequence_frames:
            image = cv2.imread(image_path)
            if image is None:
                raise FileNotFoundError("could not read image '{}'".format(image_path))
            img_height, img_width = image.shape[:2]

            gt_boxes = load_gt(path["labels"], frame_id, (img_width, img_height))
            ignore_regions = load_ignore(path["ignore"], frame_id)

            raw_dets = predictions_raw.get(frame_id, [])
            shown_dets = [d for d in raw_dets if d["score"] >= parser.threshold]

            # authoritative TP/missed call: identical greedy, highest-score-first IoU assignment
            # used by the real evaluation (net.evaluation.matching), same conf (already applied
            # above via parser.threshold) and same IoU-match threshold (0.5)
            match = classify_frame_detections(shown_dets, gt_boxes)
            gt_matched = match["gt_matched"]  # bool per GT, aligned with gt_boxes order

            det_category = [None] * len(shown_dets)
            for category in ("true_positive", "duplicate", "localization_error", "background_fp"):
                for idx in match[category]:
                    det_category[idx] = category

            # diagnostic best-IoU per GT (max over all shown detections, not the greedy claim) --
            # this is what surfaces "a detection exists near this GT but the match discarded it"
            gt_best_iou = []
            for gt_box in gt_boxes:
                best_iou = 0.0
                for det in shown_dets:
                    iou = iou_xywh(det["box"], gt_box)
                    if iou > best_iou:
                        best_iou = iou
                gt_best_iou.append(best_iou)

            n_tp = len(match["true_positive"])
            n_dup = len(match["duplicate"])
            n_loc = len(match["localization_error"])
            n_bg_fp = len(match["background_fp"])
            n_missed = sum(1 for matched in gt_matched if not matched)

            tp_ious = [gt_best_iou[g] for g, matched in enumerate(gt_matched) if matched]
            mean_tp_iou = sum(tp_ious) / len(tp_ious) if tp_ious else float("nan")

            # ---- #
            # DRAW #
            # ---- #
            for g, (x, y, w, h) in enumerate(gt_boxes):
                pt1, pt2 = (int(x), int(y)), (int(x + w), int(y + h))
                if gt_matched[g]:
                    cv2.rectangle(image, pt1, pt2, COLOR_GT_BGR, thickness=2)
                    label = "IoU={:.2f}".format(gt_best_iou[g])
                else:
                    draw_rect(image, pt1, pt2, COLOR_GT_BGR, thickness=2)
                    label = "MISS"
                # cv2.putText(image, label, (pt1[0], max(pt1[1] - 5, 0)),
                #             cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_GT_BGR, thickness=1)

            for i, det in enumerate(shown_dets):
                x, y, w, h = det["box"]
                pt1, pt2 = (int(x), int(y)), (int(x + w), int(y + h))
                color = DET_CATEGORY_COLOR_BGR[det_category[i]]
                cv2.rectangle(image, pt1, pt2, color, thickness=2)
                # cv2.putText(image, "{} {:.2f}".format(DET_CATEGORY_LABEL[det_category[i]], det["score"]),
                #             (pt1[0], max(pt1[1] - 5, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, thickness=1)

            for x, y, w, h in ignore_regions:
                draw_rect(image, (int(x), int(y)), (int(x + w), int(y + h)), COLOR_IGNORE_BGR, thickness=2)

            # per-frame summary burned into the saved image (no interactive plt.show for a batch export)
            # summary = "frame={} TP={} missed={} bg_fp={} loc={} dup={} mean_iou_tp={:.2f}".format(
            #     frame_id, n_tp, n_missed, n_bg_fp, n_loc, n_dup, mean_tp_iou)
            # cv2.putText(image, summary, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), thickness=1)

            # ---- #
            # SAVE #
            # ---- #
            cv2.imwrite(os.path.join(path_sequence, frame_id + ".jpg"), image)
            n_saved += 1

        tqdm.write("Sequence '{}' saved: {} frames -> '{}'".format(sequence, len(sequence_frames), path_sequence))

    path_output = os.path.join(path["experiment"], "output", parser.synthetic_test_split)
    print("Saved {} annotated frames under '{}'".format(n_saved, path_output))


if __name__ == "__main__":
    main()
