"""One-time prep for the dataset viewer.

Reads the raw benchmark files in ../data, writes:
  data/_extracted/<dataset>/<id>.jpg   (images that were stored as base64)
  viewer/index/<dataset>.json          (one compact record per question)

Run from anywhere:
  uv run --no-project --with pandas --with pyarrow python -I viewer/build_index.py
"""

import base64
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent  # /hackathon
DATA = ROOT / "data"
EXTRACT = DATA / "_extracted"
OUT = ROOT / "viewer" / "index"
LETTERS = "ABCDEFGHIJK"


def save_b64(b64: str, path: Path) -> None:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(base64.b64decode(b64))


def vstar():
    recs = []
    with open(DATA / "vstar_bench" / "test_questions.jsonl") as f:
        for line in f:
            r = json.loads(line)
            text = r["text"]
            question = text.split("\n(A)")[0].strip()
            options = dict(re.findall(r"\(([A-K])\)\s*([^\n]+)", text))
            recs.append({
                "id": r["question_id"],
                "image": f"/data/vstar_bench/{r['image']}",
                "question": question,
                "options": options,
                "answer": r["label"],
                "category": r["category"],
            })
    return recs


def hr_bench(res: str):
    df = pd.read_parquet(DATA / "hr_bench" / f"hr_bench_{res}.parquet")
    df["cycle_category"] = df["cycle_category"].astype(int)
    recs = []
    # Each question appears 4 times with the options rotated; rows are
    # consecutive groups of 4. Show one entry per question and keep all orders.
    for qn, start in enumerate(range(0, len(df), 4)):
        group = df.iloc[start:start + 4]
        first = group.iloc[0]
        assert (group["question"] == first["question"]).all()
        img = EXTRACT / f"hr_bench_{res}" / f"{qn}.jpg"
        save_b64(first["image"], img)
        orders = [
            {"options": {L: str(row[L]) for L in "ABCD"}, "answer": row["answer"]}
            for _, row in group.iterrows()
        ]
        recs.append({
            "id": str(qn),
            "image": f"/data/_extracted/hr_bench_{res}/{qn}.jpg",
            "question": first["question"],
            "options": orders[0]["options"],
            "answer": orders[0]["answer"],
            "category": first["category"],
            "orders": orders,
        })
    return recs


def treebench():
    df = pd.read_csv(DATA / "treebench" / "TreeBench.tsv", sep="\t")
    recs = []
    for _, r in df.iterrows():
        idx = str(r["index"])
        img = EXTRACT / "treebench" / f"{idx}.jpg"
        save_b64(r["image"], img)
        options = {L: str(r[L]).strip() for L in LETTERS if pd.notna(r[L])}
        recs.append({
            "id": idx,
            "image": f"/data/_extracted/treebench/{idx}.jpg",
            "question": r["question"],
            "options": options,
            "answer": r["answer"],
            "category": r["category"],
            "boxes": json.loads(r["target_instances"]),  # [x1, y1, x2, y2] in pixels
        })
    return recs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sets = {
        "vstar": ("V* Bench", vstar),
        "hr_bench_4k": ("HR-Bench 4K", lambda: hr_bench("4k")),
        "hr_bench_8k": ("HR-Bench 8K", lambda: hr_bench("8k")),
        "treebench": ("TreeBench", treebench),
    }
    manifest = []
    for key, (label, fn) in sets.items():
        recs = fn()
        (OUT / f"{key}.json").write_text(json.dumps(recs, ensure_ascii=False))
        manifest.append({"key": key, "label": label, "count": len(recs)})
        print(f"{label}: {len(recs)} questions")
    (OUT / "datasets.json").write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
