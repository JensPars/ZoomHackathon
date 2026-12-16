"""Many frames or one image, at the same number of visual tokens. Written before any result of frames_or_image.py existed."""
import json
import os

import numpy as np

import stats as S

MAIN = [("video4:1", "grid4:1", "MAIN   video - same views tiled in one image"), ("video4:1", "photo:1", "second video - the photo"), ("video4:1", "imgs4:1", "third  video - same views as separate images"),
        ("video4:1", "close:1", "       video - one close-up"), ("imgs4:1", "grid4:1", "       separate images - tiled in one image"), ("smooth4:1", "video4:1", "       twice the frames, same tokens"),
        ("video4:4", "grid4:4", "       4 MP: video - tiled"), ("video4:4", "photo:4", "       4 MP: video - the photo"), ("video4:1", "photo:4", "       video at 1 MP - photo at 4 MP")]
for m in ("Qwen3-VL-8B-Instruct", "Qwen3-VL-2B-Instruct", "LLaVA-OneVision-2-8B-Instruct"):
    P = []
    for b in ("vstar", "zoombench", "hrbench4k"):
        p = f"results/{m}_foi_{b}"
        part = not os.path.exists(p + ".jsonl")
        f = p + (".partial.jsonl" if part else ".jsonl")
        if not os.path.exists(f):
            continue
        D = {}
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break
            if "arm" in r:
                D.setdefault(r["arm"], {})[r["qid"]] = r
        qs = [q for q in D["photo:1"] if all(q in x for x in D.values())]
        gs = [g for g in S.groups(b, qs) if not b.startswith("hr") or len(g) == 4]
        C = {k: np.array([np.mean([x[q]["correct"] for q in g]) for g in gs]) for k, x in D.items()}
        P.append(C)
        print(f"\n=== {m} {b}{' (PARTIAL)' if part else ''}: {len(gs)} questions")
        for T in ("1", "4"):
            print(f"  {T} MP in total: " + "  ".join(f"{k.split(':')[0]} {100 * C[k].mean():.1f}" for k in C if k.endswith(":" + T)))
        for x, y, t in MAIN:
            if x in C and y in C:
                print(f"    {t}: %+.1f [%+.1f, %+.1f]" % S.boot(C[x] - C[y]))
    if len(P) > 1:
        rng = np.random.default_rng(0)
        print(f"\n=== {m}, all benchmarks together ({sum(len(C['photo:1']) for C in P)} questions)")
        for x, y, t in MAIN:
            if all(x in C and y in C for C in P):
                d = [C[x] - C[y] for C in P]
                N = sum(map(len, d))
                bs = [100 * sum(rng.choice(v, len(v)).sum() for v in d) / N for _ in range(5000)]
                print(f"    {t}: %+.1f [%+.1f, %+.1f]" % (100 * sum(v.sum() for v in d) / N, *np.percentile(bs, [2.5, 97.5])))
