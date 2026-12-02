import os

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.models.rtdetr.train import RTDETRTrainer
from ultralytics.models.rtdetr.val import RTDETRDataset
from ultralytics.models.yolo.detect import DetectionTrainer

from net.synthesis.corruptions import CONDITION_CORRUPTION, CORRUPTION_FN, SIGMA_RANGE

""" 
            SYNTHETIC ADVERSE-WEATHER AUGMENTATION 'ON-THE-FLY'

The augmentation for the train-set is hooked into the Ultralytics dataset get_image_and_label().
POLICY: fixed a priori
"""

# probability of corrupting a training sample
SYNTH_AUG_P = 0.5
# ablation (single condition: night only / fog only): same per-condition share as the 50-50 policy
SYNTH_AUG_P_SINGLE = 0.25

# severity levels (sigma) - 5 discrete ImageNet-C-style levels per corruption
# night -> low_light (sigma range [0, 4]), fog -> fog (sigma range [0, 0.95])
SIGMA_NIGHT = (0.4, 0.8, 1.2, 1.6, 2.0)
SIGMA_FOG = (0.16, 0.32, 0.48, 0.64, 0.80)

SIGMA_LEVELS = {"night": SIGMA_NIGHT, "fog": SIGMA_FOG}


def policy_summary(seed: int, condition: str = "both") -> str:
    """
    :param seed: effective seed (parser.seed)
    :param condition: "both" (night / fog, 50-50), "night" or "fog" (ablation)
    :return: human-readable policy description
    """
    return ("Synthetic augmentation (on-the-fly, train only, RAM only): ON"
            "\n  p (corrupt)  : {}"
            "\n  condition    : {}"
            "\n  SIGMA_NIGHT  : {} (uniform level)"
            "\n  SIGMA_FOG    : {} (uniform level)"
            "\n  seed         : {} (parser.seed; per-worker streams derived from it)"
            "\n  val/test     : untouched").format(SYNTH_AUG_P if condition == "both" else SYNTH_AUG_P_SINGLE,
                                                "night / fog, 50-50" if condition == "both" else condition + " only",
                                                SIGMA_NIGHT, SIGMA_FOG, seed)


def synth_augment(image: np.ndarray, rng: np.random.Generator, condition: str = "both") -> np.ndarray:
    """
    Apply the augmentation policy to one image.

    :param image: BGR uint8 HxWx3 array in [0,255] (not modified in place)
    :param rng: numpy.random.Generator
    :param condition: "both" (night / fog, 50-50, p=SYNTH_AUG_P) or "night" / "fog" (p=SYNTH_AUG_P_SINGLE)
    :return: image (same object if left clean, new array if corrupted)
    """
    if rng.random() >= (SYNTH_AUG_P if condition == "both" else SYNTH_AUG_P_SINGLE):
        return image

    if condition == "both":
        condition = "night" if rng.random() < 0.5 else "fog"
    levels = SIGMA_LEVELS[condition]
    sigma = levels[int(rng.integers(len(levels)))]

    name = CONDITION_CORRUPTION[condition]
    lo, hi = SIGMA_RANGE[name]
    assert lo <= sigma <= hi

    if name == "low_light":
        return CORRUPTION_FN[name](image, sigma, rng)
    return CORRUPTION_FN[name](image, sigma)


def _synth_rng(dataset) -> np.random.Generator:
    """
    Per-process RNG, created lazily inside each DataLoader worker (the dataset is copied per
    worker), seeded from (seed, torch.initial_seed()): the latter is already distinct per worker
    and reproducible (Ultralytics seeds the DataLoader generator), so streams never repeat
    across workers.

    :param dataset: dataset carrying the attribute `synth_seed`
    :return: numpy.random.Generator
    """
    pid = os.getpid()
    state = getattr(dataset, "synth_rng_state", None)
    if state is None or state[0] != pid:
        sequence = np.random.SeedSequence([dataset.synth_seed, torch.initial_seed() % 2 ** 63])
        state = (pid, np.random.default_rng(sequence))
        dataset.synth_rng_state = state
    return state[1]


# The datasets below subclass directly (no mixin): `dataset.__class__ = ...` in the trainer needs
# the exact same instance layout as the Ultralytics class, which a mixin placed first breaks.
class SynthYOLODataset(YOLODataset):
    __slots__ = ()

    def get_image_and_label(self, index):
        label = super().get_image_and_label(index)
        label["img"] = synth_augment(label["img"], _synth_rng(self), self.synth_condition)
        return label


class SynthRTDETRDataset(RTDETRDataset):
    __slots__ = ()

    def get_image_and_label(self, index):
        label = super().get_image_and_label(index)
        label["img"] = synth_augment(label["img"], _synth_rng(self), self.synth_condition)
        return label


class SynthTrainerMixin:
    """
    Trainer mixin: swaps the TRAIN dataset class for its synthetic-augmented counterpart.
    Val dataset (mode != "train") is left untouched.
    """
    synth_condition = "both"  # "both" / "night" / "fog": set by Train-Detector.py

    def build_dataset(self, img_path, mode="train", batch=None):
        dataset = super().build_dataset(img_path, mode, batch)
        if mode == "train":
            dataset.__class__ = SynthRTDETRDataset if isinstance(dataset, RTDETRDataset) else SynthYOLODataset
            dataset.synth_seed = self.args.seed
            dataset.synth_condition = self.synth_condition
            print("Synthetic augmentation applied to dataset: {} (mode={}, images={})".format(
                type(dataset).__name__, mode, len(dataset)))
        return dataset


class SynthDetectionTrainer(SynthTrainerMixin, DetectionTrainer):
    pass


class SynthRTDETRTrainer(SynthTrainerMixin, RTDETRTrainer):
    pass
