"""ZoomBench (inclusionAI/ZoomBench, Apache-2.0) multiple-choice questions -> benchdata/zoombench/items.jsonl, same format as prep_bench.py.
gt = the annotated evidence box. Open-ended questions are left out (they would need a judge model)."""
import collections
import json
import os
import re

from datasets import load_dataset

O = "/work3/monka/Hackt/benchdata/zoombench"
MCQ = "Answer with the option's letter from the given choices directly."
os.makedirs(f"{O}/img", exist_ok=True)
n, skip = 0, collections.Counter()
with open(f"{O}/items.jsonl", "w") as f:
    for i, r in enumerate(load_dataset("inclusionAI/ZoomBench", split="test")):
        if r["question_type"] != "mcq":
            skip[r["question_type"]] += 1
            continue
        m = list(re.finditer(r"^\s*\(?([A-H])[.):]\s*(.+?)\s*$", r["query"], re.M))
        let, lab = [x.group(1) for x in m], r["response"].strip().strip("().")[:1]
        if len(m) < 2 or lab not in let or let != [chr(65 + k) for k in range(len(let))]:
            skip["unparsed"] += 1
            continue
        q = r["query"][:m[0].start()].strip()
        p = f"{O}/img/{i}.png"
        im = r["image"].convert("RGB")
        if not os.path.exists(p):
            im.save(p)
        b = r["bbox"] if isinstance(r["bbox"], list) else json.loads(r["bbox"])
        f.write(json.dumps(dict(qid=str(i), path=p, size=list(im.size), q=q, text=q + "\n" + "\n".join(f"({x.group(1)}) {x.group(2)}" for x in m) + "\n" + MCQ,
                                label=lab, cat="", gt=[[float(v) for v in b]], choices=let)) + "\n")
        n += 1
print("zoombench", n, "multiple-choice items; left out:", dict(skip))
