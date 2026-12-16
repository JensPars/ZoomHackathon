#!/bin/sh
# usage: pipe2.sh HF_MODEL BENCH STRATEGY SRC=file-stem ARMS SUFFIX GPU_UTIL [extra refine_loc args]      any model family
M=$1; B=$2; ST=$3; SRC=$4; ARMS=$5; SUF=$6; U=$7; shift 7
cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
N=$(basename $M); BD=boxes/$N; [ "$B" != "vstar" ] && BD=$BD/$B
[ -f $BD/${SRC#*=}.json ] || python refine_loc.py --model $M --bench $B --strategies "$ST" --chunk_q 32 --gpu_util $U "$@" || exit 1
python vstar_zoom.py --model $M --bench $B --src ${SRC%%=*} --boxes_file ${SRC%%=*}=$BD/${SRC#*=}.json --suffix $SUF --arms "$ARMS" --gpu_util $U --max_num_seqs 12 --dump 0 --chunk 8
