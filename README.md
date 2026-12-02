# UAV-Synthetic-Corruptions

Code for the paper **"Synthetic Corruptions and Real Adverse Conditions in UAV Object Detection: A Reliability Study"** (Journal of Imaging, MDPI).

The study asks whether synthetic corruptions are a reliable proxy for real adverse conditions in UAV object detection. Car detectors are trained on daylight UAVDT images, synthetic **night** (low-light) and **fog** corruptions are calibrated on each detector, and performance on the synthetic test sets is compared with performance on the real night and fog test sequences. The repository also covers background false-positive analysis, dataset confounds (altitude, view, object size) and training with synthetic augmentation.

Detectors: **YOLO11-L**, **YOLO26-L** and **RT-DETR-L** ([Ultralytics](https://github.com/ultralytics/ultralytics)), three training seeds each.

## Pipeline

1. **Train** a detector on daylight images (`Train-Detector.py`).
2. **Calibrate** the corruption severity σ⋆ for each detector and condition, so that the synthetic test set matches the detector's AP50 on the real condition (`script-synthetic/Calibrate-Severity.py`).
3. **Generate** the synthetic night/fog test sets at σ⋆ (`script-synthetic/Generate-Synthetic.py`).
4. **Test** on the real test sets (`Test-Detector.py`) and on the synthetic ones (`Test-Synth-Detector.py`).
5. **Compare** real vs synthetic and run the analyses (`script-evaluation/`).
6. Optionally, **train with synthetic augmentation** (`Train-Detector.py --do_dataset_synth_augmentation[_night|_fog]`) and evaluate it (`script-evaluation/Compare-Augmentation.py`).

## Repository structure

```
UAV-Synthetic-Corruptions/
├── Train-Detector.py            # training (baseline and synthetic augmentation)
├── Test-Detector.py             # test on real test sets (daylight, night, fog)
├── Test-Synth-Detector.py       # test on synthetic test sets
├── script-synthetic/            # severity calibration and synthetic set generation
├── script-evaluation/           # real-vs-synthetic comparison and analyses
├── script-vs/                   # metric tables across experiments
├── script-output/               # per-sequence result images
├── bash/                        # commands used for all experiments (models x seeds x conditions)
├── net/                         # library code (corruptions, evaluation, metrics, paths, ...)
└── doc/
    ├── dataset-yaml/            # Ultralytics dataset YAML (set the dataset path here)
    ├── size-bins.json           # object-size bins
    └── weights/                 # pretrained weights (downloaded automatically)
```

Outputs are written to `experiments/` (one folder per run) and `doc/experiments-metrics/`.

## Installation

Tested with Python 3.10 and CUDA 11.8.

```bash
git clone https://github.com/<user>/UAV-Synthetic-Corruptions.git
cd UAV-Synthetic-Corruptions
pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Dataset

The experiments use **UAVDT** (*The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking*, Du et al., ECCV 2018), available from the [official website](https://sites.google.com/view/grli-uavdt). The dataset is not redistributed here; download it from the official source and follow its license.

Only the `car` class is used. Sequences are assigned to the daylight training/validation sets and to the daylight, night and fog test sets as described in the paper, with a frame stride of 5 for training. The code expects the following layout:

```
<UAVDT_ROOT>/
├── attributes/                                   # official UAVDT sequence attributes
│   ├── train/<sequence>_attr.txt
│   └── test/<sequence>_attr.txt
└── frameworks/ultralytics/train-daylight-car-stride5/
    ├── images/{train-daylight, validation-daylight, test-daylight, test-night, test-fog}/<sequence>_img<frame>.jpg
    ├── labels/{...same folders...}/<sequence>_img<frame>.txt      # YOLO format, class 0 = car
    ├── ignore/{test-daylight, test-night, test-fog}/<sequence>_img<frame>.txt   # ignore regions: x y w h (pixels)
    └── synthetic/                                # created by Generate-Synthetic.py
```

Set the dataset location in one of two ways:

- edit `path` in `doc/dataset-yaml/UAVDT|split=train-daylight-car-stride5.yaml`, replacing `/path/to/UAVDT` with your `<UAVDT_ROOT>`;
- or set the environment variable `UAVDT_ROOT=<UAVDT_ROOT>`.

## Usage

Run the scripts from the repository root, with the root on `PYTHONPATH`. Examples for YOLO11-L, seed 0:

```bash
# train
PYTHONPATH=. python3 Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --model=yolo11l --epochs=40

# test on real night
PYTHONPATH=. python3 Test-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-night --model=yolo11l --epochs=40 --image_size=1024

# calibrate sigma* for night
PYTHONPATH=. python3 script-synthetic/Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024

# generate the synthetic night test set
PYTHONPATH=. python3 script-synthetic/Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo11l --epochs=40 --image_size=1024

# test on the synthetic set (folder name: <model>-<condition>-s<sigma*>)
PYTHONPATH=. python3 Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=yolo11l-night-s<sigma*> --model=yolo11l --epochs=40 --image_size=1024

# compare real vs synthetic
PYTHONPATH=. python3 script-evaluation/Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo11l --epochs=40
```

Available models: `yolo11l`, `yolo26l`, `rtdetr-l`. Every script lists its options with `--help`. The files in `bash/` contain the exact commands used for all models, seeds and conditions in the paper.

## Citation

If you use this code, please cite:

```bibtex
@article{UAVSyntheticCorruptions,
  title   = {Synthetic Corruptions and Real Adverse Conditions in UAV Object Detection: A Reliability Study},
  author  = {...},
  journal = {Journal of Imaging},
  year    = {2026},
  publisher = {MDPI}
}
```

Please also cite UAVDT:

```bibtex
@inproceedings{du2018unmanned,
  title     = {The Unmanned Aerial Vehicle Benchmark: Object Detection and Tracking},
  author    = {Du, Dawei and Qi, Yuankai and Yu, Hongyang and Yang, Yifan and Duan, Kaiwen and Li, Guorong and Zhang, Weigang and Huang, Qingming and Tian, Qi},
  booktitle = {Proceedings of the European Conference on Computer Vision (ECCV)},
  pages     = {370--386},
  year      = {2018}
}
```

## License

This project is released under the [GNU AGPL-3.0](LICENSE), consistent with [Ultralytics](https://github.com/ultralytics/ultralytics), on which it builds.
