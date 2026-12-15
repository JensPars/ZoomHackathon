"""Extract benchmark images from VLMEvalKit-style TSVs (raw bytes, no re-encoding) and write one items file per benchmark:
benchdata/<bench>/items.jsonl with qid, path, size, q (question only), text (question + options + instruction), label,
cat, gt (target boxes xyxy, when the benchmark has them), choices (answer letters, or null for a number).
usage: python prep_bench.py hrbench4k mmerw treebench countbench [hrbench8k]"""
import base64
import csv
import json
import os
import sys

import pandas as pd
from PIL import Image

csv.field_size_limit(sys.maxsize)
T = "/work3/monka/TTAugV2/data/tsv"
SRC = {"hrbench4k": f"{T}/HRBench4K.tsv", "hrbench8k": "/work3/monka/Hackt/data_dl/hr_bench_8k.tsv",
       "mmerw": f"{T}/MME-RealWorld-Lite.tsv", "treebench": f"{T}/TreeBench.tsv", "countbench": f"{T}/CountBenchQA.tsv"}
MCQ = "Answer with the option's letter from the given choices directly."
OUT = "/work3/monka/Hackt/benchdata"


def options(row, bench):
    if bench == "mmerw":
        lst = eval(row["multi-choice options"], {"__builtins__": {}})      # a python list literal of "(A) ..." strings
        return [(s[1], s[4:].strip()) for s in lst]
    return [(k, str(row[k]).strip()) for k in "ABCDEFG" if k in row and isinstance(row[k], str) and row[k].strip() and row[k] != "nan"]


for bench in sys.argv[1:]:
    os.makedirs(f"{OUT}/{bench}/img", exist_ok=True)
    n = 0
    with open(f"{OUT}/{bench}/items.jsonl", "w") as f:
        for chunk in pd.read_csv(SRC[bench], sep="\t", chunksize=40, engine="python"):
            for _, row in chunk.iterrows():
                raw = base64.b64decode(row["image"])
                ext = "png" if raw[:4] == b"\x89PNG" else "jpg"
                path = f"{OUT}/{bench}/img/{row['index']}.{ext}"
                if not os.path.exists(path):
                    open(path, "wb").write(raw)
                W, H = Image.open(path).size
                q = str(row["question"]).strip()
                if bench == "countbench":
                    text, choices, label = q + "\nAnswer with a single number.", None, str(int(row["answer"]))
                else:
                    opts = options(row, bench)
                    text = q + "\n" + "\n".join(f"({k}) {v}" for k, v in opts) + "\n" + MCQ
                    choices, label = [k for k, _ in opts], str(row["answer"]).strip()
                gt = []
                if bench == "treebench" and isinstance(row.get("target_instances"), str):
                    gt = [[float(v) for v in b] for b in json.loads(row["target_instances"])]
                f.write(json.dumps(dict(qid=str(row["index"]), path=path, size=[W, H], q=q, text=text, label=label,
                                        cat=str(row.get("category", "")), gt=gt, choices=choices)) + "\n")
                n += 1
    print(bench, n, "items")
