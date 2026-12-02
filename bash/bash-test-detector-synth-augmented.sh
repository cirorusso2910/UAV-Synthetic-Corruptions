#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |           TEST DETECTOR (SYNTH-AUGMENTED)          |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# test daylight
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-YOLOv11l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-YOLOv11l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-YOLOv11l-seed2.txt
# test fog
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-fog --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-fog-YOLOv11l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-fog --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-fog-YOLOv11l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-fog --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-fog-YOLOv11l-seed2.txt
# test night
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-night --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-night-YOLOv11l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-night --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-night-YOLOv11l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-night --model=yolo11l --epochs=40 --image_size=1024 > test-synth-augmented-night-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# test daylight
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-YOLOv26l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-YOLOv26l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-YOLOv26l-seed2.txt
# test fog
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-fog --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-fog-YOLOv26l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-fog --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-fog-YOLOv26l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-fog --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-fog-YOLOv26l-seed2.txt
# test night
# seed 0
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-night --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-night-YOLOv26l-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-night --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-night-YOLOv26l-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-night --model=yolo26l --epochs=40 --image_size=1024 > test-synth-augmented-night-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# test daylight
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-daylight --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-RTDETRL-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-daylight --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-RTDETRL-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-daylight --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-daylight-RTDETRL-seed2.txt
# test fog
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-fog --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-fog-RTDETRL-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-fog --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-fog-RTDETRL-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-fog --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-fog-RTDETRL-seed2.txt
# test night
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=0 --test_split=test-night --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-night-RTDETRL-seed0.txt
# seed 1
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=1 --test_split=test-night --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-night-RTDETRL-seed1.txt
# seed 2
CUDA_VISIBLE_DEVICES=0 python3 -u Test-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation --split=train-daylight-car-stride5 --seed=2 --test_split=test-night --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-augmented-night-RTDETRL-seed2.txt
