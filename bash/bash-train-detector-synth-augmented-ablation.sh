#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |    TRAIN DETECTOR SYNTH AUGMENTED (ABLATION)      |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# night only
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=0 --model=yolo11l --epochs=40 > train-synth-augmented-night-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=1 --model=yolo11l --epochs=40 > train-synth-augmented-night-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=2 --model=yolo11l --epochs=40 > train-synth-augmented-night-YOLOv11l-seed2.txt
# fog only
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=0 --model=yolo11l --epochs=40 > train-synth-augmented-fog-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=1 --model=yolo11l --epochs=40 > train-synth-augmented-fog-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=2 --model=yolo11l --epochs=40 > train-synth-augmented-fog-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# night only
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=0 --model=yolo26l --epochs=40 > train-synth-augmented-night-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=1 --model=yolo26l --epochs=40 > train-synth-augmented-night-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=2 --model=yolo26l --epochs=40 > train-synth-augmented-night-YOLOv26l-seed2.txt
# fog only
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=0 --model=yolo26l --epochs=40 > train-synth-augmented-fog-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=1 --model=yolo26l --epochs=40 > train-synth-augmented-fog-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=2 --model=yolo26l --epochs=40 > train-synth-augmented-fog-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# night only
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=0 --model=rtdetr-l --epochs=40 > train-synth-augmented-night-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=1 --model=rtdetr-l --epochs=40 > train-synth-augmented-night-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_night --split=train-daylight-car-stride5 --seed=2 --model=rtdetr-l --epochs=40 > train-synth-augmented-night-RTDETRL-seed2.txt
# fog only
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=0 --model=rtdetr-l --epochs=40 > train-synth-augmented-fog-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=1 --model=rtdetr-l --epochs=40 > train-synth-augmented-fog-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --do_dataset_synth_augmentation_fog --split=train-daylight-car-stride5 --seed=2 --model=rtdetr-l --epochs=40 > train-synth-augmented-fog-RTDETRL-seed2.txt
