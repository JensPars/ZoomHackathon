"""TreeBench scores for a vstar_zoom.py run: accuracy overall, Perception / Reasoning and per category (the 10 columns
of TreeBench's table), per (arm, box source), plus box mIoU for every boxes JSON from refine_loc.py.

mIoU here: for each question, every annotated target box is matched to the predicted box with the highest IoU; the
question's score is the mean over its targets, and mIoU is the mean over questions. The search keeps at most 2
objects per question, so questions with 3 or more targets (78 of 405) cap below 1.

usage: python score_treebench.py --data data/treebench_vstar --results results/<model>_treebench.jsonl \
           --boxes one4m=boxes/<model>/one_4m.json,tiles=boxes/<model>/tiles_1m_0.5_2_2.json
"""
import argparse
import json

import numpy as np

CATS = [("Perception/Attributes", "Attr"), ("Perception/Material", "Mat"), ("Perception/Physical State", "Phys"),
        ("Perception/Object Retrieval", "ObjR"), ("Perception/OCR", "OCR"), ("Reasoning/Perspective Transform", "Persp"),
        ("Reasoning/Ordering", "Order"), ("Reasoning/Contact and Occlusion", "Cont"), ("Reasoning/Spatial Containment", "SpCo"),
        ("Reasoning/Comparison", "Comp")]

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--results", required=True)
ap.add_argument("--boxes", default="", help="name=path,... of refine_loc.py boxes JSONs")
a = ap.parse_args()

gt = {}
for line in open(f"{a.data}/test_questions.jsonl"):
    d = json.loads(line)
    ann = json.load(open(f"{a.data}/{d['image'].replace('.jpg', '.json')}"))
    gt[d["question_id"]] = [[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]]


def iou(b, g):
    ix, iy = max(0, min(b[2], g[2]) - max(b[0], g[0])), max(0, min(b[3], g[3]) - max(b[1], g[1]))
    inter = ix * iy
    return inter / ((b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter)


miou = {"gt": 1.0}
for kv in filter(None, a.boxes.split(",")):
    name, path = kv.split("=")
    res = json.load(open(path))["res"]
    miou[name] = float(np.mean([np.mean([max((iou(b, g) for b in res[q]["boxes"]), default=0.0) for g in gs])
                                for q, gs in gt.items() if q in res]))

by = {}
for line in open(a.results):
    r = json.loads(line)
    by.setdefault((r["arm"], r["src"]), {})[r["qid"]] = r

head = f"{'arm':10s} {'box':6s} {'all':>5s} {'perc':>5s} {'reas':>5s} " + " ".join(f"{s:>5s}" for _, s in CATS) + f" {'mIoU':>5s} {'tok':>5s}"
lines = [f"# TreeBench n={len(gt)}  {a.results}", head]
for (arm, src), d in by.items():
    rows = list(d.values())
    acc = lambda f: 100 * np.mean([r["correct"] for r in rows if f(r["cat"])]) if any(f(r["cat"]) for r in rows) else float("nan")
    cells = [acc(lambda c: True), acc(lambda c: c.startswith("Perception")), acc(lambda c: c.startswith("Reasoning"))]
    cells += [acc(lambda c, k=k: c == k) for k, _ in CATS]
    m = miou.get(src, float("nan"))
    lines.append(f"{arm:10s} {src:6s} " + " ".join(f"{v:5.1f}" for v in cells) + f" {m:5.3f} {np.mean([r['ptok'] for r in rows]):5.0f}")
if len(next(iter(by.values()))) < len(gt):
    lines.append(f"NOTE: {len(next(iter(by.values())))} of {len(gt)} questions answered (--n subset)")
out = a.results.replace(".jsonl", "_treebench.txt")
open(out, "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
