#!/bin/sh
#BSUB -q gpuh100
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -J frames_2B
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=20GB]"
#BSUB -o /work3/monka/Hackt/benchmark_queue_outputs/frames_2B_%J.out

cd /work3/monka/Hackt
. /work3/monka/TTAugV2/.venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python vstar_zoom.py --model Qwen/Qwen3-VL-2B-Instruct --src gt --suffix _frames --arms "img,img+vid@2,vid@2,img+vid@2s,vid@2s,img+vid@4,vid@4,img+vid@4s,vid@4s,img+vid@4p,vid@4p,img+vid@8,vid@8,img+vid@8s,vid@8s,img+vid@8p,vid@8p,img+vid@16,vid@16,img+vid@16s,vid@16s,img+vid@16p,vid@16p,img+vid@32,vid@32,img+vid@32s,vid@32s,img+vid@32p,vid@32p,img+vid@48,vid@48,img+vid@48s,vid@48s,img+vid@48p,vid@48p" --gpu_util 0.85 --dump 0 --chunk 8
