#!/bin/sh
# usage: ior.sh BENCH GPU_UTIL [8B/4B/2B]     look, erase what was seen, look somewhere else (3 rounds); one tour per round
B=$1; U=$2; M=${3:-8B}; N=Qwen3-VL-$M-Instruct; cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate
BD=boxes/$N; [ "$B" != "vstar" ] && BD=$BD/$B
[ -f $BD/ior_4m_3.json ] || python refine_loc.py --model Qwen/$N --bench $B --strategies ior@4m:3 --chunk_q 32 --gpu_util $U || exit 1
python -c "
import json
d=json.load(open('$BD/ior_4m_3.json'))['res']
for k in range(3): json.dump(dict(res={q:v['alts'][k] for q,v in d.items()}),open('$BD/ior_r%d.json'%k,'w'))"
python vstar_zoom.py --model Qwen/$N --bench $B --src r0,r1,r2 --boxes_file r0=$BD/ior_r0.json,r1=$BD/ior_r1.json,r2=$BD/ior_r2.json --max_up 4 --frame_px 1048576 --max_frames 8 \
  --arms img4,img4+vid --suffix _ior --gpu_util $U --max_num_seqs 12 --dump 0 --chunk 8
