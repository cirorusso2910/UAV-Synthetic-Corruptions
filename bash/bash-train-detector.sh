#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |                   TRAIN DETECTOR                  |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --model=yolo11l --epochs=40 > train-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --model=yolo11l --epochs=40 > train-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --model=yolo11l --epochs=40 > train-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --model=yolo26l --epochs=40 > train-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --model=yolo26l --epochs=40 > train-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --model=yolo26l --epochs=40 > train-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --model=rtdetr-l --epochs=40 > train-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --model=rtdetr-l --epochs=40 > train-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Train-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --model=rtdetr-l --epochs=40 > train-RTDETRL-seed2.txt
