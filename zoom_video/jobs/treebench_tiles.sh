#!/bin/bash
# Tile search + zoom answering on TreeBench (405 questions), one GPU, DTU HPC (LSF).
#
#   Set REPO, VENV and WORK below, then from the login node:
#     mkdir -p logs && bsub < zoom_video/jobs/treebench_tiles.sh            # full run
#     mkdir -p logs && N=20 bsub < zoom_video/jobs/treebench_tiles.sh       # smoke test, first 20 questions
#
# Steps: download TreeBench -> convert to V* layout -> refine_loc.py (one-shot 4 MP boxes + tile search)
#        -> vstar_zoom.py (plain image, oracle boxes, one-shot boxes, tile-search boxes) -> score_treebench.py
# Expected time with 8B on one A100: about 45 min (V* took ~6 min search + ~9 min answering for 191 questions).

#BSUB -J treebench_tiles
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 3:00
#BSUB -o logs/treebench_tiles_%J.out
#BSUB -e logs/treebench_tiles_%J.err

set -euo pipefail

REPO=${REPO:-$HOME/ZoomHackathon}                      # checkout of zoom-video-vstar
VENV=${VENV:-/work3/$USER/venvs/vllm/bin/activate}     # vLLM 0.34 + transformers 5.22 (same as the V* runs)
WORK=${WORK:-/work3/$USER/zoom_treebench}             # data, boxes and results go here
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
N=${N:-0}                                             # 0 = all 405 questions

export HF_HOME=${HF_HOME:-/work3/$USER/.cache/huggingface}   # keep model weights off the small home quota
source "$VENV"
cd "$REPO/zoom_video"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

DATA=$WORK/treebench_vstar
NAME=$(basename "$MODEL")
BOXES=$WORK/boxes/$NAME
mkdir -p "$WORK/results"

# 1. TreeBench -> V* layout (skipped when already done; can also be run on the login node beforehand)
if [ ! -f "$DATA/test_questions.jsonl" ]; then
    python -c "from huggingface_hub import hf_hub_download as d; print(d('HaochenWang/TreeBench', 'TreeBench.tsv', repo_type='dataset', local_dir='$WORK/raw'))"
    python prep_treebench.py --tsv "$WORK/raw/TreeBench.tsv" --out "$DATA"
fi

# 2. Box search: one-shot at native resolution (baseline) and the tile search
python refine_loc.py --model "$MODEL" --data "$DATA" --out "$WORK" --n "$N" \
    --strategies one@4m,tiles@1m:0.5:2:2

# 3. Answer with each box source: oracle (TreeBench target_instances), one-shot, tile search
python vstar_zoom.py --model "$MODEL" --data "$DATA" --out "$WORK/results" --n "$N" --suffix _treebench \
    --src gt,one4m,tiles --boxes_file "one4m=$BOXES/one_4m.json,tiles=$BOXES/tiles_1m_0.5_2_2.json" \
    --arms img,img4,img+crop,img+vid,img+traj

# 4. TreeBench breakdown (Perception / Reasoning / 10 categories) + box mIoU
if [ "$N" != 0 ]; then TAG=${NAME}_n${N}_treebench; else TAG=${NAME}_treebench; fi   # not $(... && ...): exits 1 under set -e when N=0
python score_treebench.py --data "$DATA" --results "$WORK/results/$TAG.jsonl" \
    --boxes "one4m=$BOXES/one_4m.json,tiles=$BOXES/tiles_1m_0.5_2_2.json"
