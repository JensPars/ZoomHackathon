#!/bin/sh
# usage: askn.sh BENCH GPU_UTIL [8B/4B/2B or a Hugging Face id]   three sampled region proposals from one look, one small tour each
B=$1; U=$2; M=${3:-8B}; case $M in */*) ID=$M;; *) ID=Qwen/Qwen3-VL-$M-Instruct;; esac
N=$(basename $ID); cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
BD=boxes/$N; [ "$B" != "vstar" ] && BD=$BD/$B
[ -f $BD/ask_4m_3.json ] || python refine_loc.py --model $ID --bench $B --strategies ask@4m:3 --chunk_q 32 --gpu_util $U || exit 1
python -c "
import json,sys
d=json.load(open('$BD/ask_4m_3.json'))['res']
for k in range(3): json.dump(dict(res={q:v['alts'][k] for q,v in d.items()}),open('$BD/ask_4m_s%d.json'%k,'w'))"
python vstar_zoom.py --model $ID --bench $B --src s0,s1,s2 --boxes_file s0=$BD/ask_4m_s0.json,s1=$BD/ask_4m_s1.json,s2=$BD/ask_4m_s2.json --gpu_util $U --max_num_seqs 16 --dump 0 --chunk 8 \
  --max_up 4 --arms img4,img4+vid --suffix _askn
