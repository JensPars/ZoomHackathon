"""Two parts of MME-RealWorld that need a second run (make them after the runs they depend on):
  mmerwgu   questions where the first reply pointed nowhere      (needs boxes/.../mmerw/ask_4m.json)   -> job fallback_mmerw
  mmerwz    questions that Zoom-Refine answered with "(E)"        (needs results/..._mmerw_baselines.jsonl) -> job zr_ban_mmerw"""
import json
import os

B = "/work3/monka/Hackt/benchdata"
I = [x for x in open(f"{B}/mmerw/items.jsonl") if x.strip()]
found = {q: r["found"] for q, r in json.load(open("/work3/monka/Hackt/boxes/Qwen3-VL-8B-Instruct/mmerw/ask_4m.json"))["res"].items()}
E = {r["qid"] for r in map(json.loads, open("/work3/monka/Hackt/results/Qwen3-VL-8B-Instruct_mmerw_baselines.jsonl")) if r["method"] == "zoomrefine4" and r["pred"] == "E"}
for n, f in (("mmerwgu", lambda q: not found[q]), ("mmerwz", lambda q: q in E)):
    os.makedirs(f"{B}/{n}", exist_ok=True)
    k = [x for x in I if f(json.loads(x)["qid"])]
    open(f"{B}/{n}/items.jsonl", "w").writelines(k)
    print(n, len(k))
