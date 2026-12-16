#!/bin/bash
cd /work3/monka/Hackt; . /work3/monka/TTAugV2/.venv/bin/activate; export CUDA_VISIBLE_DEVICES=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
CMD="python vstar_zoom.py --model Qwen/Qwen3-VL-2B-Instruct --n 24 --chunk 6 --src gt --arms img,img+vid --gpu_util 0.5 --out smoke"
$CMD --suffix _full > logs/smoke_full.log 2>&1; echo "full rc=$?"; tail -3 logs/smoke_full.log
$CMD --suffix _res > logs/smoke_res1.log 2>&1 & P=$!
until grep -q "12/24 questions" logs/smoke_res1.log || ! kill -0 $P 2>/dev/null; do sleep 0.1; done; kill -9 $P; sleep 4
for e in $(ps -u monka -o pid,ppid,args | awk '$0 ~ /VLLM::EngineCore/ && $2==1 {print $1}'); do kill -9 $e; done; sleep 3
ls -la smoke
$CMD --suffix _res > logs/smoke_res2.log 2>&1; echo "resumed rc=$?"; grep -E "resuming|questions," logs/smoke_res2.log
python - <<'EOF'
import json,glob
L=lambda f:{(r["qid"],r["src"],r["arm"]):(r["pred"],r["correct"]) for r in map(json.loads,open(f))}
a=L(glob.glob("smoke/*_full.jsonl")[0]); b=L(glob.glob("smoke/*_res.jsonl")[0])
print("rows",len(a),len(b),"same keys",a.keys()==b.keys(),"different answers",sum(a[k]!=b[k] for k in a if k in b))
EOF
