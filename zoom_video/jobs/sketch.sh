#!/bin/bash
# Reasoning with visual primitives (sketch.py) on TreeBench (405 questions), one GPU, DTU HPC (LSF): the model plans a
# sketch as JSON shapes, code draws them one by one, and the answer is read from the photo alone, the JSON as text,
# the drawing video, the same steps as images, the finished sketch as one image, and video + JSON.
#
#   Set REPO, VENV and WORK below, then from the login node:  mkdir -p logs && bsub < zoom_video/jobs/sketch.sh
#
# 1 planning call + up to 6 one-token answer calls per question, each with the 4 MP photo in the prompt.

#BSUB -J sketch
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 4:00
#BSUB -o logs/sketch_%J.out
#BSUB -e logs/sketch_%J.err

set -euo pipefail

REPO=${REPO:-$HOME/ZoomHackathon}
VENV=${VENV:-/work3/$USER/venvs/vllm/bin/activate}     # vLLM 0.34 + transformers 5.22
WORK=${WORK:-/work3/$USER/zoom_treebench}             # data and results go here (TreeBench data is reused if present)
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
SHAPES=${SHAPES:-6}                                   # shapes the model may draw, at most
N=${N:-0}                                             # 0 = all questions

export HF_HOME=${HF_HOME:-/work3/$USER/.cache/huggingface}
source "$VENV"
cd "$REPO/zoom_video"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

TREE=$WORK/treebench_vstar
OUT=$WORK/results/sketch
NAME=$(basename "$MODEL")
mkdir -p "$OUT"

if [ ! -f "$TREE/test_questions.jsonl" ]; then
    python -c "from huggingface_hub import hf_hub_download as d; print(d('HaochenWang/TreeBench', 'TreeBench.tsv', repo_type='dataset', local_dir='$WORK/raw'))"
    python prep_treebench.py --tsv "$WORK/raw/TreeBench.tsv" --out "$TREE"
fi

python sketch.py --model "$MODEL" --data "$TREE" --out "$OUT" --n "$N" --shapes "$SHAPES"

# TreeBench breakdown (Perception / Reasoning / 10 categories) per arm
if [ "$N" != 0 ]; then TAG=${NAME}_treebench_vstar_n${N}; else TAG=${NAME}_treebench_vstar; fi
python score_treebench.py --data "$TREE" --results "$OUT/${TAG}_sketch_rows.jsonl"
