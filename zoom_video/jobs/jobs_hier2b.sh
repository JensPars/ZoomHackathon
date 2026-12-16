#!/bin/sh
#BSUB -q gpua40
#BSUB -n 4
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -W 24:00
#BSUB -J hier_2B
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -o /work3/monka/Hackt/benchmark_queue_outputs/hier_2B_%J.out
cd /work3/monka/Hackt
. /work3/monka/TTAugV2/.venv/bin/activate
nvidia-smi --query-gpu=name,memory.total --format=csv
python refine_loc.py --model Qwen/Qwen3-VL-2B-Instruct --strategies bin@1m:0.25:1,bin@1m:0.25:1:2,bin@2m:0.25:1,binvp@1m:0.25:1,binvp@2m:0.25:1,som@1m:0.15:1,som@2m:0.15:1,som@4m:0.15:1 --gpu_util 0.85
