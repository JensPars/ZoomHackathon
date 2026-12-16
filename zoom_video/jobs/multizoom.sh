#!/bin/bash
# Answer, point at several regions, show many different zoom tours, combine the answers (multizoom.py) on V* (191 questions)
# and TreeBench (405 questions), one GPU, DTU HPC (LSF).
#
#   Set REPO, VENV and WORK below, then from the login node:  mkdir -p logs && bsub < zoom_video/jobs/multizoom.sh
#
# V* runs first, so its results exist even if the job runs out of time on TreeBench. About 5 to 10 calls per question,
# each with the 4 MP photo (and an 8-frame 1 MP zoom video) in the prompt.

#BSUB -J multizoom
#BSUB -q gpua100
#BSUB -gpu "num=1:mode=exclusive_process"
#BSUB -n 4
#BSUB -R "span[hosts=1]"
#BSUB -R "rusage[mem=16GB]"
#BSUB -W 4:00
#BSUB -o logs/multizoom_%J.out
#BSUB -e logs/multizoom_%J.err

set -euo pipefail

REPO=${REPO:-$HOME/ZoomHackathon}
VENV=${VENV:-/work3/$USER/venvs/vllm/bin/activate}     # vLLM 0.34 + transformers 5.22
WORK=${WORK:-/work3/$USER/zoom_treebench}             # data and results go here (TreeBench data is reused if present)
MODEL=${MODEL:-Qwen/Qwen3-VL-8B-Instruct}
K=${K:-6}                                             # regions asked for, at most
N=${N:-0}                                             # 0 = all questions

export HF_HOME=${HF_HOME:-/work3/$USER/.cache/huggingface}
source "$VENV"
cd "$REPO/zoom_video"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

VSTAR=$WORK/vstar_bench
TREE=$WORK/treebench_vstar
OUT=$WORK/results/multizoom
NAME=$(basename "$MODEL")
mkdir -p "$OUT"

if [ ! -f "$VSTAR/test_questions.jsonl" ]; then
    python -c "from huggingface_hub import snapshot_download as d; print(d('craigwu/vstar_bench', repo_type='dataset', local_dir='$VSTAR'))"
fi
if [ ! -f "$TREE/test_questions.jsonl" ]; then
    python -c "from huggingface_hub import hf_hub_download as d; print(d('HaochenWang/TreeBench', 'TreeBench.tsv', repo_type='dataset', local_dir='$WORK/raw'))"
    python prep_treebench.py --tsv "$WORK/raw/TreeBench.tsv" --out "$TREE"
fi

python multizoom.py --model "$MODEL" --data "$VSTAR" --out "$OUT" --n "$N" --k "$K" --suffix _tours
python multizoom.py --model "$MODEL" --data "$TREE" --out "$OUT" --n "$N" --k "$K" --suffix _tours

# TreeBench breakdown (Perception / Reasoning / 10 categories) for every way of combining the regions
if [ "$N" != 0 ]; then TAG=${NAME}_treebench_vstar_n${N}; else TAG=${NAME}_treebench_vstar; fi
python score_treebench.py --data "$TREE" --results "$OUT/${TAG}_tours_multizoom_rows.jsonl"
