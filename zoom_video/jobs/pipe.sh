#!/bin/sh
# usage: pipe.sh MODEL BENCH "STRATEGIES" "SRC=strategy-file-stem,..." "ARMS" SUFFIX [GPU_UTIL]
# localize with refine_loc.py, then answer with vstar_zoom.py using the saved boxes
M=$1; BENCH=$2; STRATS=$3; SRCS=$4; ARMS=$5; SUF=$6; U=${7:-0.85}
cd /work3/monka/Hackt
. /work3/monka/TTAugV2/.venv/bin/activate
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv
EXTRA=""; [ "$BENCH" = "hrbench8k" ] && EXTRA="--tile_max 60"     # 8K images would need about 195 native tiles per object
echo "$STRATS" | grep -q "16m" && EXTRA="$EXTRA --max_model_len 20480"   # a 16 MP image is about 16k tokens
python refine_loc.py --model Qwen/Qwen3-VL-$M-Instruct --bench $BENCH --strategies "$STRATS" --chunk_q 32 --gpu_util $U $EXTRA || exit 1
BD=boxes/Qwen3-VL-$M-Instruct; [ "$BENCH" != "vstar" ] && BD=$BD/$BENCH
BF=""; SL=""
for kv in $(echo $SRCS | tr ',' ' '); do n=${kv%%=*}; f=${kv#*=}; BF="$BF,$n=$BD/$f.json"; SL="$SL,$n"; done
python vstar_zoom.py --model Qwen/Qwen3-VL-$M-Instruct --bench $BENCH --src ${SL#,} --boxes_file ${BF#,} --suffix $SUF --arms "$ARMS" --gpu_util $U --max_num_seqs 16 --dump 0 --chunk 8
