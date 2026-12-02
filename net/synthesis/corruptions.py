import hashlib

import numpy as np

"""
Shared synthetic-corruption generators for Adverse-Weather: imported by both
Calibrate-Severity.py (sigma bisection, in-memory only) and Generate-Synthetic.py
(final on-disk set), so the corruption applied during calibration and the one
applied to build the final set are byte-for-byte the same function.

Both corruptions operate on numpy arrays (BGR uint8, HxWx3, matching cv2.imread /
Ultralytics ndarray source convention), preserve image dimensions, and return a
corrupted array of the same shape/dtype.
"""

CORRUPTION_PARAMS_VERSION = "v1"

# fog: atmospheric scattering model I = J*(1-f) + A*f, spatially-constant transmission
FOG_ATMOSPHERIC_LIGHT = 235.0

# low-light: gamma darkening + signal-dependent Poisson-Gaussian noise
LOW_LIGHT_READ_NOISE_BASE = 2.0       # gaussian read-noise std at sigma=0
LOW_LIGHT_READ_NOISE_SLOPE = 6.0      # gaussian read-noise std growth per unit sigma
LOW_LIGHT_PHOTON_GAIN_SLOPE = 4.0     # photon-count falloff per unit sigma (poisson shot noise)

CORRUPTION_PARAMS = {
    "low_light": {
        "read_noise_base": LOW_LIGHT_READ_NOISE_BASE,
        "read_noise_slope": LOW_LIGHT_READ_NOISE_SLOPE,
        "photon_gain_slope": LOW_LIGHT_PHOTON_GAIN_SLOPE,
    },
    "fog": {
        "atmospheric_light": FOG_ATMOSPHERIC_LIGHT,
    },
}


def make_rng(seed, frame_id):
    """
    Deterministic per-frame RNG: the same (seed, frame_id) pair always yields the
    same noise stream, on any process/run -- this is what keeps the low-light noise
    realization identical between the sigma bisection (Calibrate-Severity.py) and the
    final synthetic-set generation (Generate-Synthetic.py), for a given sigma.

    :param seed: analysis seed (parser.analysis_seed), fixed across training seeds
    :param frame_id: frame identifier (filename stem)
    :return: numpy.random.Generator
    """
    digest = hashlib.sha256("{}|{}".format(seed, frame_id).encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:8], byteorder="big")
    return np.random.default_rng(seed_int)


def low_light(image, sigma, rng):
    """
    Gamma darkening I' = (I/255)^(1+sigma) followed by signal-dependent Poisson
    (photon shot) noise plus additive Gaussian (read) noise, both growing with sigma.

    :param image: numpy array, BGR uint8, HxWx3 (or HxW)
    :param sigma: severity in [0, 4]; 0 = no corruption
    :param rng: numpy.random.Generator (see make_rng), fixes the noise realization
    :return: corrupted image, same shape/dtype as input
    """
    image_f = image.astype(np.float64)
    darkened = (image_f / 255.0) ** (1.0 + sigma) * 255.0

    gain = 1.0 / (1.0 + LOW_LIGHT_PHOTON_GAIN_SLOPE * sigma)
    photon = rng.poisson(darkened * gain) / gain

    read_noise_std = LOW_LIGHT_READ_NOISE_BASE + LOW_LIGHT_READ_NOISE_SLOPE * sigma
    noisy = photon + rng.normal(0.0, read_noise_std, size=image_f.shape)

    return np.clip(noisy, 0, 255).astype(np.uint8)


def fog(image, sigma):
    """
    Atmospheric scattering model, spatially-constant transmission: I = J*(1-f) + A*f,
    f = sigma (fog density), A = FOG_ATMOSPHERIC_LIGHT.

    :param image: numpy array, BGR/RGB uint8, HxWx3 (or HxW)
    :param sigma: severity in [0, 0.95]
    :return: corrupted image, same shape/dtype as input
    """
    image_f = image.astype(np.float64)
    foggy = image_f * (1.0 - sigma) + FOG_ATMOSPHERIC_LIGHT * sigma
    return np.clip(foggy, 0, 255).astype(np.uint8)


CORRUPTION_FN = {"low_light": low_light, "fog": fog}
CONDITION_CORRUPTION = {"night": "low_light", "fog": "fog"}
SIGMA_RANGE = {"low_light": (0.0, 4.0), "fog": (0.0, 0.95)}
