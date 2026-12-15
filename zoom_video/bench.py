"""Benchmark items in one format: qid, path, size, q (question only), text (question + options + instruction), label, cat,
gt (target boxes xyxy, may be empty), choices (answer letters, or None: V* letters come from its text, CountBench is a number).
V* is read from its raw folder; the others from benchdata/<bench>/items.jsonl (prep_bench.py)."""
import json

from PIL import Image

RAW = "/work3/monka/TTAugV2/data/vstar_raw"


def load_dir(folder, n=0):
    """A benchmark folder in the V* layout: test_questions.jsonl (question_id, image, text, label, category, and optionally
    question = the question alone, letters = the allowed answer letters) and one <image>.json per image with "bbox" (x, y, w, h).
    V* itself, or the output of prep_treebench.py."""
    out = []
    for line in open(f"{folder}/test_questions.jsonl"):
        d = json.loads(line)
        ann = json.load(open(f"{folder}/{d['image'].replace('.jpg', '.json')}"))
        path = f"{folder}/{d['image']}"
        out.append(dict(qid=d["question_id"], path=path, size=list(Image.open(path).size), q=d.get("question", d["text"].split("\n")[0]),
                        text=d["text"], label=d["label"], cat=d["category"],
                        gt=[[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]], choices=d.get("letters")))
    return out[:n] if n else out


def load(bench="vstar", n=0):
    if bench == "vstar":
        out = load_dir(RAW)
    else:
        out = [json.loads(line) for line in open(f"/work3/monka/Hackt/benchdata/{bench}/items.jsonl")]
    return out[:n] if n else out
