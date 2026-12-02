import argparse
import json
import os
import subprocess
from datetime import datetime

import torch
import ultralytics
from ultralytics import RTDETR

from net.model.model import DETECTORS
from net.paths import PROJECT_ROOT



def json_safe(value):
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    return str(value)


def manifest(parser: argparse.Namespace,
            experiment_ID: str,
            path: dict,
            net,
            results,
            GPU_name: str) -> dict:
    """
    Write manifest.json: captures everything the experiment-ID does not (resolved
    optimizer/lr/scheduler, actual epochs run, package/hardware versions, git commit),
    so the experiment can be reconstructed exactly

    :param parser: parser of parameters-parsing
    :param experiment_ID: experiment-ID
    :param path: dict of experiment path and data-YAML path
    :param net: trained detector model
    :param results: metrics returned by net.train()
    :param GPU_name: GPU-device name
    :return: manifest dict
    """

    detector = DETECTORS[parser.model]
    is_rtdetr = detector["loader"] is RTDETR

    trainer = net.trainer
    resolved_args = json_safe(vars(trainer.args)) if hasattr(trainer, "args") else {}

    # trainer.args.optimizer stays "auto" verbatim even after Ultralytics resolves it
    # internally (build_optimizer resolves name/lr/momentum into local variables, it
    # does NOT write them back to trainer.args). The real resolved optimizer only
    # exists on the live torch.optim.Optimizer object, so read it from there.
    optimizer_resolved = {}
    if getattr(trainer, "optimizer", None) is not None:
        opt = trainer.optimizer
        pg = opt.param_groups[0]
        optimizer_resolved = {
            "type": type(opt).__name__,
            "lr0": pg.get("lr"),
            "momentum_or_beta1": pg.get("momentum", (pg.get("betas") or [None])[0]),
            "weight_decay": pg.get("weight_decay"),
        }

    # actual epochs run (may stop early via patience), read from the trainer's
    # 0-indexed epoch counter rather than assuming parser.epochs was reached
    effective_epochs = getattr(trainer, "epoch", None)
    effective_epochs = effective_epochs + 1 if isinstance(effective_epochs, int) else parser.epochs

    best_path = str(trainer.best) if hasattr(trainer, "best") else os.path.join(path["experiment"], "weights", "best.pt")
    last_path = str(trainer.last) if hasattr(trainer, "last") else os.path.join(path["experiment"], "weights", "last.pt")

    results_dict = json_safe(getattr(results, "results_dict", {})) if results is not None else {}

    if is_rtdetr:
        determinism_note = ("RT-DETR: seed sets weight init / data order / augmentation sampling, but "
                            "deterministic=True was NOT used (F.grid_sample has no deterministic CUDA "
                            "backward). Reproducibility is approximate, not exact.")
    else:
        determinism_note = "YOLO: deterministic=True used with a fixed seed. Reproducibility is exact."

    try:
        result = subprocess.run(["git", "rev-parse", "HEAD"],
                                cwd=PROJECT_ROOT,
                                capture_output=True,
                                text=True,
                                shell=False)
        git_commit = result.stdout.strip() if result.returncode == 0 else "no-git"
    except FileNotFoundError:
        git_commit = "no-git"

    manifest_dict = {
        "experiment_id": experiment_ID,
        "detector": detector["name"],
        "weights": detector["weights"],
        "loader": detector["loader"].__name__,
        "dataset": parser.dataset,
        "split": parser.split,
        "data_yaml": path["data_yaml"],
        "seed": parser.seed,
        "do_dataset_synth_augmentation": parser.do_dataset_synth_augmentation,
        "do_dataset_synth_augmentation_night": parser.do_dataset_synth_augmentation_night,
        "do_dataset_synth_augmentation_fog": parser.do_dataset_synth_augmentation_fog,
        "image_size": parser.image_size,
        "patience": parser.patience,
        "batch": parser.batch,
        "epochs_requested": parser.epochs,
        "epochs_effective": effective_epochs,
        "determinism": determinism_note,
        "resolved_trainer_args": resolved_args,
        "optimizer_resolved": optimizer_resolved,
        "final_metrics": results_dict,
        "weights_best": best_path,
        "weights_last": last_path,
        "gpu_name": GPU_name,
        "versions": {
            "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "git_commit": git_commit,
        "timestamp": datetime.now().isoformat(),
    }

    path_manifest = os.path.join(path["experiment"], "manifest.json")
    with open(path_manifest, "w") as file:
        json.dump(manifest_dict, file, indent=2)

    return manifest_dict
