#!/bin/bash
# Reasoning with visual primitives (sketch.py) on BLINK spatial tasks (509 questions) and CV-Bench (2,638 questions), one GPU, DTU HPC (LSF): the model plans a
# sketch as JSON shapes, code draws them one by one, and the answer is read from the photo alone, the JSON as text,
# the drawing video, the same steps as images, the finished sketch as one image, and video + JSON.
#
#   Set REPO, VENV and WORK below, then from the login node:  mkdir -p logs && bsub < zoom_video/jobs/sketch_mc.sh
#
# 1 planning call + up to 6 one-token answer calls per question, each with the photo at 1 MP in the prompt.

#BSUB -J sketch_mc
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 8:00
#BSUB -o logs/sketch_mc_%J.out
#BSUB -e logs/sketch_mc_%J.err

set -euo pipefail

REPO=${REPO:-$HOME/ZoomHackathon}
VENV=${VENV:-/work3/$USER/venvs/vllm/bin/activate}     # vLLM 0.34 + transformers 5.22
WORK=${WORK:-/work3/$USER/zoom_treebench}             # data and results go here (BLINK runs first: it is small)
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
SHAPES=${SHAPES:-6}                                   # shapes the model may draw, at most
N=${N:-0}                                             # 0 = all questions

export HF_HOME=${HF_HOME:-/work3/$USER/.cache/huggingface}
source "$VENV"
cd "$REPO/zoom_video"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

OUT=$WORK/results/sketch
mkdir -p "$OUT"
python -c "import pyarrow" 2>/dev/null || uv pip install pyarrow || pip install pyarrow    # prep_mc.py reads the parquet files

for B in blink cvbench; do
    DATA=$WORK/${B}_vstar
    [ -f "$DATA/test_questions.jsonl" ] || python prep_mc.py --bench "$B" --out "$DATA"
    python sketch.py --model "$MODEL" --data "$DATA" --out "$OUT" --n "$N" --shapes "$SHAPES" --photo_px 1048576   # these photos are small (mostly under 0.5 MP): 1 MP is already an enlargement
done
