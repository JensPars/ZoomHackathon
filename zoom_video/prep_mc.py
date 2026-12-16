"""CV-Bench and BLINK (single-image spatial tasks, val split) in the V* folder layout, so sketch.py / explore.py /
multizoom.py take them with --data: test_questions.jsonl (image, text, question, category, question_id, label, letters)
plus <id>.jpg and <id>.json (bbox: [] where the benchmark has no target boxes).

  cvbench  nyu-visionx/CV-Bench, 2,638 questions: 2D Count, 2D Relation, 3D Depth, 3D Distance (the 3D images come with
           the objects' boxes already drawn in red / blue / green)
  blink    BLINK-Benchmark/BLINK val, 509 questions: Relative_Depth (points A and B are marked in the image),
           Spatial_Relation, Object_Localization (boxes A and B are drawn), Counting
usage: python prep_mc.py --bench cvbench --out data/cvbench_vstar
"""
import argparse
import io
import json
import os

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--bench", required=True, choices=["cvbench", "blink"])
ap.add_argument("--out", required=True)
ap.add_argument("--raw", default="", help="download folder (default <out>/../raw_<bench>)")
a = ap.parse_args()
raw = a.raw or os.path.join(os.path.dirname(a.out.rstrip("/")), f"raw_{a.bench}")
os.makedirs(a.out, exist_ok=True)
TAIL = "\nAnswer with the option's letter from the given choices directly."
BLINK = ["Relative_Depth", "Spatial_Relation", "Object_Localization", "Counting"]
files = ([("nyu-visionx/CV-Bench", f) for f in ("test_2d.parquet", "test_3d.parquet")] if a.bench == "cvbench"
         else [("BLINK-Benchmark/BLINK", f"{t}/val-00000-of-00001.parquet") for t in BLINK])
n, cats = 0, {}
with open(f"{a.out}/test_questions.jsonl", "w") as out:
    for repo, f in files:
        t = pq.read_table(hf_hub_download(repo, f, repo_type="dataset", local_dir=raw))
        for r in t.to_pylist():
            if a.bench == "cvbench":
                img, cat, bbox = r["image"], f"{r['type']} {r['task']}", r["bbox"] or []
            else:
                assert r["image_2"] is None, r["idx"]       # single-image tasks only
                img, cat, bbox = r["image_1"], r["sub_task"], []
            qid = str(r["idx"])
            Image.open(io.BytesIO(img["bytes"])).convert("RGB").save(f"{a.out}/{qid}.jpg", quality=95)
            json.dump(dict(target_object=[], bbox=[[b[0], b[1], b[2] - b[0], b[3] - b[1]] for b in bbox if len(b) == 4]), open(f"{a.out}/{qid}.json", "w"))
            letters = [chr(65 + i) for i in range(len(r["choices"]))]
            label = r["answer"].strip("()")
            assert label in letters and all(f"({L})" in r["prompt"] for L in letters), (qid, r["prompt"])
            out.write(json.dumps(dict(image=f"{qid}.jpg", text=r["prompt"].rstrip() + TAIL, question=r["question"], category=cat,
                                      question_id=qid, label=label, letters=letters)) + "\n")
            n += 1
            cats[cat] = cats.get(cat, 0) + 1
print(f"{n} questions -> {a.out}: " + ", ".join(f"{k} {v}" for k, v in cats.items()))
