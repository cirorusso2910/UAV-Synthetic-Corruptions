#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |                TEST SYNTH DETECTOR                |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# test synth night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=yolo11l-night-s1.062 --model=yolo11l --epochs=40 --image_size=1024 > test-synth-night-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --synthetic_test_split=yolo11l-night-s0.719 --model=yolo11l --epochs=40 --image_size=1024 > test-synth-night-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --synthetic_test_split=yolo11l-night-s1.188 --model=yolo11l --epochs=40 --image_size=1024 > test-synth-night-YOLOv11l-seed2.txt
# test synth fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=yolo11l-fog-s0.712 --model=yolo11l --epochs=40 --image_size=1024 > test-synth-fog-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --synthetic_test_split=yolo11l-fog-s0.668 --model=yolo11l --epochs=40 --image_size=1024 > test-synth-fog-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --synthetic_test_split=yolo11l-fog-s0.586 --model=yolo11l --epochs=40 --image_size=1024 > test-synth-fog-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# test synth night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=yolo26l-night-s0.250 --model=yolo26l --epochs=40 --image_size=1024 > test-synth-night-YOLOv26l-seed0.txt
# seed 1 (night not converged: no sigma*)
# CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --synthetic_test_split=yolo26l-night-sTODO --model=yolo26l --epochs=40 --image_size=1024 > test-synth-night-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --synthetic_test_split=yolo26l-night-s0.031 --model=yolo26l --epochs=40 --image_size=1024 > test-synth-night-YOLOv26l-seed2.txt
# test synth fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=yolo26l-fog-s0.727 --model=yolo26l --epochs=40 --image_size=1024 > test-synth-fog-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --synthetic_test_split=yolo26l-fog-s0.731 --model=yolo26l --epochs=40 --image_size=1024 > test-synth-fog-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --synthetic_test_split=yolo26l-fog-s0.735 --model=yolo26l --epochs=40 --image_size=1024 > test-synth-fog-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# test synth night
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=rtdetr-l-night-s1.438 --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-night-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --synthetic_test_split=rtdetr-l-night-s2.000 --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-night-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --synthetic_test_split=rtdetr-l-night-s1.500 --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-night-RTDETRL-seed2.txt
# test synth fog
# seed 0
# CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --synthetic_test_split=rtdetr-l-fog-s0.813 --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-fog-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --synthetic_test_split=rtdetr-l-fog-s0.816 --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-fog-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Test-Synth-Detector.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --synthetic_test_split=rtdetr-l-fog-s0.883 --model=rtdetr-l --epochs=40 --image_size=1024 > test-synth-fog-RTDETRL-seed2.txt
