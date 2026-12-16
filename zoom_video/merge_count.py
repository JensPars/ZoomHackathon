"""Merge whole-photo and tile detections into one set of instances per question; compare merge rules on the dev half (even image ids), report the
held-out half, and write the chosen boxes for the count video. usage: python merge_count.py Qwen3-VL-8B-Instruct countqa"""
import json
import re
import sys

import numpy as np

import bench
import stats as S

M, B = sys.argv[1], sys.argv[2]
D = f"/work3/monka/Hackt/boxes/{M}/{B}"
raw = json.load(open(f"{D}/count_raw.json"))
items = {it["qid"]: it for it in bench.load(B)}
img_id = lambda q: int(re.findall(r"\d+", q)[0])  # noqa: E731


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


area = lambda b: (b[2] - b[0]) * (b[3] - b[1])  # noqa: E731


def dedupe(bs, iou=0.6, ios=0.8):
    """Keep in the given order; drop a box that overlaps a kept one (IoU) or lies mostly inside / around it (share of the smaller box)."""
    out = []
    for b in bs:
        if all((i := inter(b, k)) / (area(b) + area(k) - i) < iou and i / min(area(b), area(k)) < ios for k in out):
            out.append(b)
    return out


def full(q):
    return dedupe([b for v in raw[q] if v["g"] == 1 for b in v["boxes"]], 0.6, 1.1)


def tiles(q, g, edge=True):
    W, H = items[q]["size"]
    inn, cut = [], []
    for v in raw[q]:
        if v["g"] != g:
            continue
        x1, y1, x2, y2 = v["v"]
        ex, ey = 0.01 * (x2 - x1), 0.01 * (y2 - y1)
        for b in v["boxes"]:
            c = (b[0] < x1 + ex and x1 > 1) or (b[1] < y1 + ey and y1 > 1) or (b[2] > x2 - ex and x2 < W - 1) or (b[3] > y2 - ey and y2 < H - 1)
            (cut if c else inn).append(b)
    return dedupe(inn + (cut if edge else []))            # complete boxes first, boxes cut by a tile edge only if nothing covers them


RULES = {"full": full, "tiles 2x2": lambda q: tiles(q, 2), "tiles 3x3": lambda q: tiles(q, 3)}
for t in (6, 10, 15, 20):
    RULES[f"2x2 if full > {t}"] = lambda q, t=t: tiles(q, 2) if len(full(q)) > t else full(q)
    RULES[f"3x3 if full > {t}"] = lambda q, t=t: tiles(q, 3) if len(full(q)) > t else full(q)
    RULES[f"largest of full/2x2 if full > {t}"] = lambda q, t=t: max(full(q), tiles(q, 2), key=len) if len(full(q)) > t else full(q)
    RULES[f"middle of full/2x2/3x3 if full > {t}"] = lambda q, t=t: sorted([full(q), tiles(q, 2), tiles(q, 3)], key=len)[1] if len(full(q)) > t else full(q)
qs = [q for q in items if q in raw]
dev, held = [q for q in qs if img_id(q) % 2 == 0], [q for q in qs if img_id(q) % 2 == 1]
lab = {q: int(items[q]["label"]) for q in qs}
cnt = {r: {q: len(f(q)) for q in qs} for r, f in RULES.items()}
acc = lambda r, s: 100 * np.mean([cnt[r][q] == lab[q] for q in s])  # noqa: E731
mae = lambda r, s: np.mean([abs(cnt[r][q] - lab[q]) for q in s])  # noqa: E731
big = [q for q in qs if lab[q] > 20]
for r in sorted(RULES, key=lambda r: -acc(r, dev)):
    print(f"{r:34s} dev acc {acc(r, dev):5.1f} mae {mae(r, dev):5.2f} | held acc {acc(r, held):5.1f} mae {mae(r, held):5.2f}" + (f" | truth > 20: acc {acc(r, big):5.1f} mae {mae(r, big):5.1f}" if big else ""))
best = max(RULES, key=lambda r: (acc(r, dev), -mae(r, dev)))
d = S.boot([float(cnt[best][q] == lab[q]) - float(cnt["full"][q] == lab[q]) for q in held])
print(f"chosen on dev: {best}; held-out gain over the whole photo alone %+.1f [%+.1f, %+.1f]" % d)
json.dump(dict(rule=best, res={q: dict(boxes=RULES[best](q)) for q in qs}), open(f"{D}/count_merged.json", "w"))
