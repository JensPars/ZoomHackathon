#!/bin/sh
# usage: ask.sh BENCH GPU_UTIL [MODEL: 8B/4B/2B or a full Hugging Face id]    answer + regions in one call, then a high-magnification tour
B=$1; U=$2; M=${3:-8B}; case $M in */*) ID=$M;; *) ID=Qwen/Qwen3-VL-$M-Instruct;; esac
N=$(basename $ID); cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
BD=boxes/$N; [ "$B" != "vstar" ] && BD=$BD/$B
[ -f $BD/ask_4m.json ] || python refine_loc.py --model $ID --bench $B --strategies ask@4m --chunk_q 32 --gpu_util $U || exit 1
SRC=ask; BF=ask=$BD/ask_4m.json; [ -f $BD/one_4m.json ] && SRC=ask,one4m && BF=$BF,one4m=$BD/one_4m.json
python vstar_zoom.py --model $ID --bench $B --src $SRC --boxes_file $BF --gpu_util $U --max_num_seqs 12 --dump 0 --chunk 8 --max_up 4 \
  --frame_px 1048576 --max_frames 8 --arms img+vid,img4+vid,img4+crop --suffix _askbig
