#!/bin/bash
# Closed-loop camera exploration (explore.py: confidence optimiser + model-controlled camera) on V* (191 questions)
# and TreeBench (405 questions), one GPU, DTU HPC (LSF).
#
#   Set REPO, VENV and WORK below, then from the login node:  mkdir -p logs && bsub < zoom_video/jobs/explore.sh
#
# V* runs first, so its results exist even if the job runs out of time on TreeBench. Each benchmark loads the model once
# and runs both modes. Rough cost per question: opt ~35 one-token calls with a video in the prompt, vla ~6 short calls.

#BSUB -J explore
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 8:00
#BSUB -o logs/explore_%J.out
#BSUB -e logs/explore_%J.err

set -euo pipefail

REPO=${REPO:-$HOME/ZoomHackathon}
VENV=${VENV:-/work3/$USER/venvs/vllm/bin/activate}     # vLLM 0.34 + transformers 5.22
WORK=${WORK:-/work3/$USER/zoom_treebench}             # data and results go here (TreeBench data is reused if present)
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
MODES=${MODES:-opt,vla}
N=${N:-0}                                             # 0 = all questions
STEPS=${STEPS:-4}

export HF_HOME=${HF_HOME:-/work3/$USER/.cache/huggingface}
source "$VENV"
cd "$REPO/zoom_video"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

VSTAR=$WORK/vstar_bench
TREE=$WORK/treebench_vstar
OUT=$WORK/results/explore
NAME=$(basename "$MODEL")
mkdir -p "$OUT"

if [ ! -f "$VSTAR/test_questions.jsonl" ]; then
    python -c "from huggingface_hub import snapshot_download as d; print(d('craigwu/vstar_bench', repo_type='dataset', local_dir='$VSTAR'))"
fi
if [ ! -f "$TREE/test_questions.jsonl" ]; then
    python -c "from huggingface_hub import hf_hub_download as d; print(d('HaochenWang/TreeBench', 'TreeBench.tsv', repo_type='dataset', local_dir='$WORK/raw'))"
    python prep_treebench.py --tsv "$WORK/raw/TreeBench.tsv" --out "$TREE"
fi

python explore.py --model "$MODEL" --data "$VSTAR" --out "$OUT" --modes "$MODES" --n "$N" --steps "$STEPS"
python explore.py --model "$MODEL" --data "$TREE" --out "$OUT" --modes "$MODES" --n "$N" --steps "$STEPS"

# TreeBench breakdown (Perception / Reasoning / 10 categories) for img, opt and vla
if [ "$N" != 0 ]; then TAG=${NAME}_treebench_vstar_n${N}; else TAG=${NAME}_treebench_vstar; fi
python score_treebench.py --data "$TREE" --results "$OUT/${TAG}_explore_rows.jsonl"
