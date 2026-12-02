#!/bin/bash

#  | ================================================= |
#  |                 ADVERSE WEATHER                   |
#  |                    REANALYSIS                     |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# reanalysis night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo11l --epochs=40 > reanalysis-night-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=yolo11l --epochs=40 > reanalysis-night-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=yolo11l --epochs=40 > reanalysis-night-YOLOv11l-seed2.txt
# reanalysis fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=yolo11l --epochs=40 > reanalysis-fog-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=yolo11l --epochs=40 > reanalysis-fog-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=yolo11l --epochs=40 > reanalysis-fog-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# reanalysis night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo26l --epochs=40 > reanalysis-night-YOLOv26l-seed0.txt
# seed 1 (night not converged: no sigma*)
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=yolo26l --epochs=40 > reanalysis-night-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=yolo26l --epochs=40 > reanalysis-night-YOLOv26l-seed2.txt
# reanalysis fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=yolo26l --epochs=40 > reanalysis-fog-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=yolo26l --epochs=40 > reanalysis-fog-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=yolo26l --epochs=40 > reanalysis-fog-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# reanalysis night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=rtdetr-l --epochs=40 > reanalysis-night-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=rtdetr-l --epochs=40 > reanalysis-night-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=rtdetr-l --epochs=40 > reanalysis-night-RTDETRL-seed2.txt
# reanalysis fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=rtdetr-l --epochs=40 > reanalysis-fog-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=rtdetr-l --epochs=40 > reanalysis-fog-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Operating-Point-Reanalysis.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=rtdetr-l --epochs=40 > reanalysis-fog-RTDETRL-seed2.txt
