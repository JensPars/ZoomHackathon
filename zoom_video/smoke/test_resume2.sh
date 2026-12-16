#!/bin/bash
cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate; export CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
reap() { sleep 4; for e in $(ps -u monka -o pid,ppid,args | awk '$0 ~ /VLLM::EngineCore/ && $2==1 {print $1}'); do kill -9 $e; done; sleep 3; }
CMD="python refine_loc.py --model Qwen/Qwen3-VL-2B-Instruct --bench vstar --strategies ref@1m:0.5:2 --chunk_q 48 --gpu_util 0.5"
$CMD --out smoke/a > logs/smoke_r0.log 2>&1; echo "refine full rc=$?"
$CMD --out smoke/b > logs/smoke_r1.log 2>&1 & P=$!
until [ "$(grep -c '"_done"' smoke/b/boxes/*/*.partial.jsonl 2>/dev/null)" = "2" ] || ! kill -0 $P 2>/dev/null; do sleep 0.1; done; kill -9 $P; reap
$CMD --out smoke/b > logs/smoke_r2.log 2>&1; echo "refine resumed rc=$?"; grep -h -E "resuming" logs/smoke_r2.log; grep -h view_hit logs/smoke_r0.log logs/smoke_r2.log
find smoke/a smoke/b -name "*.json*"
