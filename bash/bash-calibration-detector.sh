#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |               CALIBRATION DETECTOR                |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# calibration night
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024 > calibration-night-YOLOv11l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024 > calibration-night-YOLOv11l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024 > calibration-night-YOLOv11l-seed2.txt
# calibration fog
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024 > calibration-fog-YOLOv11l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024 > calibration-fog-YOLOv11l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=yolo11l --epochs=40 --image_size=1024 > calibration-fog-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# calibration night
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo26l --epochs=40 --image_size=1024 > calibration-night-YOLOv26l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo26l --epochs=40 --image_size=1024 > calibration-night-YOLOv26l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --condition=night --subset_fraction=1 --model=yolo26l --epochs=40 --image_size=1024 > calibration-night-YOLOv26l-seed2.txt
# calibration fog
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=yolo26l --epochs=40 --image_size=1024 > calibration-fog-YOLOv26l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=yolo26l --epochs=40 --image_size=1024 > calibration-fog-YOLOv26l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=yolo26l --epochs=40 --image_size=1024 > calibration-fog-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# calibration night
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=night --subset_fraction=1 --model=rtdetr-l --epochs=40 --image_size=1024 > calibration-night-RTDETRL-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --condition=night --subset_fraction=1 --model=rtdetr-l --epochs=40 --image_size=1024 > calibration-night-RTDETRL-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --condition=night --subset_fraction=1 --model=rtdetr-l --epochs=40 --image_size=1024 > calibration-night-RTDETRL-seed2.txt
# calibration fog
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=rtdetr-l --epochs=40 --image_size=1024 > calibration-fog-RTDETRL-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=rtdetr-l --epochs=40 --image_size=1024 > calibration-fog-RTDETRL-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Calibrate-Severity.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --condition=fog --subset_fraction=1 --model=rtdetr-l --epochs=40 --image_size=1024 > calibration-fog-RTDETRL-seed2.txt
