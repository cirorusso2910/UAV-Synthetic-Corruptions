#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |                COMPARE REAL-SYNTH                 |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# compare night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo11l --epochs=40 > compare-night-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=yolo11l --epochs=40 > compare-night-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=yolo11l --epochs=40 > compare-night-YOLOv11l-seed2.txt
# compare fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=yolo11l --epochs=40 > compare-fog-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=yolo11l --epochs=40 > compare-fog-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=yolo11l --epochs=40 > compare-fog-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# compare night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo26l --epochs=40 > compare-night-YOLOv26l-seed0.txt
# seed 1 (night not converged: no sigma*)
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=yolo26l --epochs=40 > compare-night-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=yolo26l --epochs=40 > compare-night-YOLOv26l-seed2.txt
# compare fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=yolo26l --epochs=40 > compare-fog-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=yolo26l --epochs=40 > compare-fog-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=yolo26l --epochs=40 > compare-fog-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# compare night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=rtdetr-l --epochs=40 > compare-night-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=rtdetr-l --epochs=40 > compare-night-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=rtdetr-l --epochs=40 > compare-night-RTDETRL-seed2.txt
# compare fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=rtdetr-l --epochs=40 > compare-fog-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=rtdetr-l --epochs=40 > compare-fog-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Compare-Real-Synth.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=rtdetr-l --epochs=40 > compare-fog-RTDETRL-seed2.txt
