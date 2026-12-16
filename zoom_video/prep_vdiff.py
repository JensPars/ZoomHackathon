"""VDiff-Bench (elaine1wan/image_diff_data): two images + a 4-way question -> benchdata/vdiff (items.jsonl, img/<i>_a.jpg, img/<i>_b.jpg)."""
import collections
import json
import os

from datasets import load_dataset

O = "/work3/monka/Hackt/benchdata/vdiff"
os.makedirs(f"{O}/img", exist_ok=True)
n, C = 0, collections.Counter()
with open(f"{O}/items.jsonl", "w") as f:
    for i, r in enumerate(load_dataset("elaine1wan/image_diff_data", split="train")):
        ch = {k: v for k, v in r["choices"].items() if v}
        if r["ground_truth"] not in ch:
            continue
        a, b = r["image_1"].convert("RGB"), r["image_2"].convert("RGB")
        for s, im in (("a", a), ("b", b)):
            im.save(f"{O}/img/{i}_{s}.jpg", quality=95)
        f.write(json.dumps(dict(qid=str(i), a=f"{O}/img/{i}_a.jpg", b=f"{O}/img/{i}_b.jpg", size=list(a.size), size_b=list(b.size), choices=ch, label=r["ground_truth"], cat=r["category"])) + "\n")
        n += 1
        C[r["category"]] += 1
print(n, "items", dict(C))
