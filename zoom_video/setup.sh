#!/bin/bash
# One-time setup after cloning: fixes the paths, installs the packages, downloads the benchmarks. usage: bash setup.sh [paths|env|data]   (no argument = all)
set -e
ROOT=$(cd "$(dirname "$0")" && pwd); cd "$ROOT"; W=${1:-all}
if [ $W = all ] || [ $W = paths ]; then            # the scripts were written with absolute paths of our cluster; point them at this folder
  F=$(grep -rlE '/work3/monka' --include='*.py' --include='*.sh' --include='*.txt' . --exclude-dir=.venv --exclude=setup.sh || true)
  [ -n "$F" ] && sed -i "s#/work3/monka/Hackt#@ROOT@#g; s#/work3/monka/TTAugV2/.venv#@ROOT@/.venv#g; s#/work3/monka/TTAugV2/data#@ROOT@/data#g; s#/work3/monka/.CACHE#@ROOT@/.cache_hf#g; s#@ROOT@#$ROOT#g" $F
  mkdir -p logs results boxes benchdata data/tsv data_dl .cache_hf
fi
if [ $W = all ] || [ $W = env ]; then              # Python 3.12
  if command -v uv >/dev/null; then uv venv --python 3.12 .venv; uv pip install --python .venv/bin/python -r requirements.txt      # uv also fetches Python 3.12
  else python3.12 -m venv .venv; .venv/bin/pip install -U pip; .venv/bin/pip install -r requirements.txt; fi
  # only for VideoChat3 (spacetime.py, phases.py): pip install --target .overlay_tf transformers==4.57.1
fi
if [ $W = all ] || [ $W = data ]; then
  . .venv/bin/activate; H=https://huggingface.co/datasets
  hf download craigwu/vstar_bench --repo-type dataset --local-dir data/vstar_raw
  [ -f data/tsv/HRBench4K.tsv ] || curl -L -o data/tsv/HRBench4K.tsv $H/DreamMr/HR-Bench/resolve/main/hr_bench_4k.tsv
  [ -f data_dl/hr_bench_8k.tsv ] || curl -L -o data_dl/hr_bench_8k.tsv $H/DreamMr/HR-Bench/resolve/main/hr_bench_8k.tsv
  [ -f data/tsv/MME-RealWorld-Lite.tsv ] || curl -L -o data/tsv/MME-RealWorld-Lite.tsv $H/yifanzhang114/MME-RealWorld-Base64/resolve/main/mme_realworld_lite.tsv
  [ -f data/tsv/TreeBench.tsv ] || curl -L -o data/tsv/TreeBench.tsv $H/HaochenWang/TreeBench/resolve/main/TreeBench.tsv
  python prep_bench.py hrbench4k hrbench8k mmerw treebench
  python prep_zoombench.py
  # counting sets (old report only): python prep_pixmo.py
fi
echo "setup done: $W"
