"""Convert HR-Bench (DreamMr/HR-Bench, hr_bench_4k.parquet / hr_bench_8k.parquet) into the V* folder layout that
vstar_zoom.py and refine_loc.py read, so both run on it with --data <out>:

  <out>/test_questions.jsonl   one line per row: image, text, question, category (single / cross), question_id, label,
                               letters, cycle (0-3)
  <out>/<h>.jpg                the image (decoded from the base64 column), one file per distinct image
  <out>/<h>.json               {"target_object": [], "bbox": []}  (HR-Bench has no box annotations, so no oracle arm)

Each of the 200 questions per split appears 4 times with the options rotated (cycle_category 0-3); all rows are kept.
refine_loc.py searches each distinct (image, question) once and reuses the boxes for the 4 rotations.
Prompt text follows the V* format: question, "(A) option" lines, "Answer with the option's letter from the given
choices directly."

usage: python prep_hrbench.py --parquet hr_bench_4k.parquet --out data/hrbench4k_vstar
"""
import argparse
import base64
import hashlib
import json
import os

import pyarrow.parquet as pq

ASK = "Answer with the option's letter from the given choices directly."
ap = argparse.ArgumentParser()
ap.add_argument("--parquet", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

n, imgs = 0, set()
with open(f"{a.out}/test_questions.jsonl", "w") as f:
    for batch in pq.ParquetFile(a.parquet).iter_batches(batch_size=4):   # 8K images: keep few rows in memory
        for r in batch.to_pylist():
            h = hashlib.md5(r["image"].encode()).hexdigest()[:16]
            if h not in imgs:
                imgs.add(h)
                if not os.path.exists(f"{a.out}/{h}.jpg"):
                    with open(f"{a.out}/{h}.jpg", "wb") as g:
                        g.write(base64.b64decode(r["image"]))
                with open(f"{a.out}/{h}.json", "w") as g:
                    json.dump({"target_object": [], "bbox": []}, g)
            q = " ".join(str(r["question"]).split())
            text = q + "\n" + "\n".join(f"({L}) {' '.join(str(r[L]).split())}" for L in "ABCD") + "\n" + ASK
            f.write(json.dumps(dict(image=f"{h}.jpg", text=text, question=q, category=r["category"], question_id=str(r["index"]),
                                    label=r["answer"], letters=list("ABCD"), cycle=r["cycle_category"])) + "\n")
            n += 1
print(f"{n} rows, {len(imgs)} images -> {a.out}")
