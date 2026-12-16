#!/bin/sh
# usage: film.sh BENCH GPU_UTIL [8B/4B/2B]     one method for every question: the model decides whether to zoom or to count
B=$1; U=$2; M=${3:-8B}; N=Qwen3-VL-$M-Instruct; cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
BD=boxes/$N; [ "$B" != "vstar" ] && BD=$BD/$B
[ -f $BD/film_4m.json ] || python refine_loc.py --model Qwen/$N --bench $B --strategies film@4m --chunk_q 32 --gpu_util $U || exit 1
python vstar_zoom.py --model Qwen/$N --bench $B --src film --boxes_file film=$BD/film_4m.json --max_up 4 --frame_px 1048576 --max_frames 8 --arms vid,img4+vid --suffix _film --gpu_util $U --max_num_seqs 12 --dump 0 --chunk 8
