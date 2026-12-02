#!/bin/bash

#  | ================================================= |
#  |                  ADVERSE WEATHER                  |
#  |                GENERATE SYNTHETIC                 |
#  | ================================================= |

# --------- #
# YOLOv11-L #
# --------- #
# generate synthetic night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo11l --epochs=40 --image_size=1024 > generate-synthetic-night-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=yolo11l --epochs=40 --image_size=1024 > generate-synthetic-night-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=yolo11l --epochs=40 --image_size=1024 > generate-synthetic-night-YOLOv11l-seed2.txt
# generate synthetic fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=yolo11l --epochs=40 --image_size=1024 > generate-synthetic-fog-YOLOv11l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=yolo11l --epochs=40 --image_size=1024 > generate-synthetic-fog-YOLOv11l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=yolo11l --epochs=40 --image_size=1024 > generate-synthetic-fog-YOLOv11l-seed2.txt

# --------- #
# YOLOv26-L #
# --------- #
# generate synthetic night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=yolo26l --epochs=40 --image_size=1024 > generate-synthetic-night-YOLOv26l-seed0.txt
# seed 1 (night not converged: no sigma*)
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=yolo26l --epochs=40 --image_size=1024 > generate-synthetic-night-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=yolo26l --epochs=40 --image_size=1024 > generate-synthetic-night-YOLOv26l-seed2.txt
# generate synthetic fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=yolo26l --epochs=40 --image_size=1024 > generate-synthetic-fog-YOLOv26l-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=yolo26l --epochs=40 --image_size=1024 > generate-synthetic-fog-YOLOv26l-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=yolo26l --epochs=40 --image_size=1024 > generate-synthetic-fog-YOLOv26l-seed2.txt

# --------- #
# RT-DETR-L #
# --------- #
# generate synthetic night
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=night --model=rtdetr-l --epochs=40 --image_size=1024 > generate-synthetic-night-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=night --model=rtdetr-l --epochs=40 --image_size=1024 > generate-synthetic-night-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=night --model=rtdetr-l --epochs=40 --image_size=1024 > generate-synthetic-night-RTDETRL-seed2.txt
# generate synthetic fog
# seed 0
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=0 --condition=fog --model=rtdetr-l --epochs=40 --image_size=1024 > generate-synthetic-fog-RTDETRL-seed0.txt
# seed 1
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=1 --condition=fog --model=rtdetr-l --epochs=40 --image_size=1024 > generate-synthetic-fog-RTDETRL-seed1.txt
# seed 2
#CUDA_VISIBLE_DEVICES=0 python3 -u Generate-Synthetic.py --dataset=UAVDT --split=train-daylight-car-stride5 --seed=2 --condition=fog --model=rtdetr-l --epochs=40 --image_size=1024 > generate-synthetic-fog-RTDETRL-seed2.txt
