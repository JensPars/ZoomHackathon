#!/bin/bash
# 32B on a whole GPU: V*, HR-Bench 4K, ZoomBench, then MME-RealWorld
cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate; export CUDA_VISIBLE_DEVICES=$1
for b in vstar zoombench hrbench4k mmerw; do
  for t in 1 2 3; do [ -f results/Qwen3-VL-32B-Instruct-FP8_pf_${b}_lean.jsonl ] && break; python pf.py --bench $b --lean 1 --think 0 --suffix _lean --gpu_util 0.9 --seqs 24 --chunk 24 > logs/pf32_$b.log 2>&1; sleep 5; done
done
