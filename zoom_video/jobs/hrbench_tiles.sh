#!/bin/bash
# Tile search + zoom answering on HR-Bench (4K or 8K, 800 rows = 200 questions x 4 option rotations), one H100 (p1 queue).
#
#   From the login node (data already converted with prep_hrbench.py into $WORK/hrbench<split>_vstar).
#   Environment variables set before bsub do not reach the job here, so pass them with -env:
#     mkdir -p logs && bsub -env "all,SPLIT=4k" < zoom_video/jobs/hrbench_tiles.sh
#     mkdir -p logs && bsub -env "all,SPLIT=8k" < zoom_video/jobs/hrbench_tiles.sh
#     -env "all,SPLIT=4k,N=20" for a smoke test on the first 20 rows
#
# Tests the best V* arm (tile-search box, full image + zoom video) against the greedy baselines (full image 1 MP, native <= 4 MP).
# Steps: refine_loc.py (tile search; each distinct question searched once) -> vstar_zoom.py
#        -> score_hrbench.py (FSP / FCP / avg / circular). HR-Bench has no box annotations, so there is no oracle arm.

#BSUB -J hrbench_tiles
#BSUB -q p1
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 12:00
#BSUB -o logs/hrbench_tiles_%J.out
#BSUB -e logs/hrbench_tiles_%J.err

set -euo pipefail

REPO=${REPO:-/work3/$USER/ZoomHackathon}
VENV=${VENV:-/work3/$USER/venvs/vllm/bin/activate}
WORK=${WORK:-/work3/$USER/zoom_hrbench}
MODEL=${MODEL:-Qwen/Qwen2.5-VL-7B-Instruct}
SPLIT=${SPLIT:-4k}
N=${N:-0}
GPU_UTIL=${GPU_UTIL:-0.8}                              # lower on the shared interactive GPUs

export HF_HOME=${HF_HOME:-/work3/$USER/cache}   # Qwen2.5-VL-7B weights already cached here
export HF_HUB_OFFLINE=1
export VLLM_USE_FLASHINFER_SAMPLER=0
source "$VENV"
cd "$REPO/zoom_video"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "model $MODEL  split $SPLIT  n $N  commit $(git rev-parse --short HEAD)"

DATA=$WORK/hrbench${SPLIT}_vstar
OUT=$WORK/$SPLIT
NAME=$(basename "$MODEL")
BOXES=$OUT/boxes/$NAME
mkdir -p "$OUT/results"

# 1. Box search: the tile search (the best V* method)
python refine_loc.py --model "$MODEL" --data "$DATA" --out "$OUT" --n "$N" --gpu_util "$GPU_UTIL" --strategies tiles@1m:0.5:2:2 \
    || echo "refine_loc.py exited $? (vLLM can crash at shutdown after saving); continuing if the boxes exist"
test -f "$BOXES/tiles_1m_0.5_2_2.json"

# 2. Answer with each box source
python vstar_zoom.py --model "$MODEL" --data "$DATA" --out "$OUT/results" --n "$N" --gpu_util "$GPU_UTIL" --suffix "_hrbench$SPLIT" \
    --src tiles --boxes_file "tiles=$BOXES/tiles_1m_0.5_2_2.json" --arms img,img4,img+vid \
    || echo "vstar_zoom.py exited $?; continuing if the results exist"
TAG=$NAME$([ "$N" != 0 ] && echo "_n$N")_hrbench$SPLIT
test -f "$OUT/results/$TAG.jsonl"

# 3. HR-Bench scores
python score_hrbench.py --data "$DATA" --results "$OUT/results/$TAG.jsonl"
