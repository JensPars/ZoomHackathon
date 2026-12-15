"""Convert TreeBench (HaochenWang/TreeBench, TreeBench.tsv) into the V* folder layout that vstar_zoom.py and
refine_loc.py read, so both run on it with --data <out>:

  <out>/test_questions.jsonl   one line per question: image, text, question, category, question_id, label, letters
  <out>/<index>.jpg            the image (decoded from the TSV's base64)
  <out>/<index>.json           {"target_object": [], "bbox": [[x, y, w, h], ...]}  from target_instances (x1, y1, x2, y2)

Prompt text follows the V* format: question, one "(A) option" line per option, then "Answer with the option's letter
from the given choices directly." The 68 Perception/OCR questions carry no option columns (the question and options are
printed in the image), so their text has no option lines, as in TreeBench's own prompt; their allowed letters come from
the "multi-choice options" column and are stored in "letters".

usage: python prep_treebench.py --tsv TreeBench.tsv --out data/treebench_vstar
"""
import argparse
import base64
import json
import os
import re

import pandas as pd

LETTERS = "ABCDEFGHIJK"
ASK = "Answer with the option's letter from the given choices directly."

ap = argparse.ArgumentParser()
ap.add_argument("--tsv", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

def parse_mc(mc):
    """Options from the "multi-choice options" text: "A. x\nB. y", also "A x\nB y" and "A. x B. y" on one line.
    Takes consecutive labels A, B, C, ... for as long as each appears."""
    mc, pos = str(mc), []
    for L in LETTERS:
        m = re.compile(rf"(?:^|\s){L}[.\s]").search(mc, pos[-1][1] if pos else 0)
        if not m:
            break
        pos.append((L, m.end(), m.start()))
    return {L: " ".join(mc[e:(pos[k + 1][2] if k + 1 < len(pos) else len(mc))].split()) for k, (L, e, _) in enumerate(pos)}


df = pd.read_csv(a.tsv, sep="\t")
n_ocr, repaired = 0, []
with open(f"{a.out}/test_questions.jsonl", "w") as f:
    for _, r in df.iterrows():
        idx = str(r["index"])
        img = f"{a.out}/{idx}.jpg"
        if not os.path.exists(img):
            with open(img, "wb") as g:
                g.write(base64.b64decode(r["image"]))
        boxes = json.loads(r["target_instances"])
        with open(f"{a.out}/{idx}.json", "w") as g:
            json.dump({"target_object": [], "bbox": [[x1, y1, x2 - x1, y2 - y1] for x1, y1, x2, y2 in boxes]}, g)

        question = " ".join(str(r["question"]).split())          # 6 questions have stray newlines
        opts = {L: " ".join(str(r[L]).split()) for L in LETTERS if pd.notna(r[L])}
        if opts and r["answer"] not in opts:                     # option columns split wrongly (index 330: A holds A and B)
            opts = parse_mc(r["multi-choice options"])
            repaired.append(idx)
        if opts:
            letters = list(opts)
            text = question + "\n" + "\n".join(f"({L}) {o}" for L, o in opts.items()) + "\n" + ASK
        else:                                                    # OCR: options are in the image
            n_ocr += 1
            letters = list(parse_mc(r["multi-choice options"]))
            text = question + "\n" + ASK
        assert r["answer"] in letters, (idx, r["answer"], letters)
        f.write(json.dumps(dict(image=f"{idx}.jpg", text=text, question=question, category=r["category"],
                                question_id=idx, label=r["answer"], letters=letters)) + "\n")

print(f"{len(df)} questions -> {a.out} ({n_ocr} with options only in the image; "
      f"options re-read from the full text for {repaired or 'none'})")
