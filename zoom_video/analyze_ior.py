"""Look somewhere else: round 1 = ask(); rounds 2 and 3 after erasing what was seen. One zoom tour per round; keep the most confident answer."""
import json
import os

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
for b, n in (("", "vstar"), ("_zoombench", "zoombench"), ("_hrbench4k", "hrbench4k")):
    if not os.path.exists(f"{Q}{b}_ior.jsonl"):
        continue
    R = S.load(f"{Q}{b}_ior.jsonl")
    T = [R[(f"r{k}", "img4+vid")] for k in range(3)]
    gs = S.groups(n, T[0])
    m = lambda f: np.array([np.mean([f(q) for q in g]) for g in gs])  # noqa: E731
    z = {r["qid"]: r for r in map(json.loads, open(f"{Q}{b}_baselines.jsonl")) if r["method"] == "zoomrefine4"}
    one, zr = m(lambda q: T[0][q]["correct"]), m(lambda q: z[q]["correct"])
    print(f"{n}: round 1 {100 * one.mean():.1f}, round 2 alone {100 * m(lambda q: T[1][q]['correct']).mean():.1f}, round 3 alone {100 * m(lambda q: T[2][q]['correct']).mean():.1f}; any round right {100 * m(lambda q: max(t[q]['correct'] for t in T)).mean():.1f}")
    for k in (2, 3):
        x = m(lambda q: max((t[q] for t in T[:k]), key=lambda r: r["conf"])["correct"])
        print(f"   surest of {k} rounds {100 * x.mean():.1f} | over round 1 %+.1f [%+.1f, %+.1f] | over Zoom-Refine %+.1f [%+.1f, %+.1f]" % (*S.boot(x - one), *S.boot(x - zr)))
    for t in (0.6, 0.8, 0.9):
        x = m(lambda q: (T[0][q] if T[0][q]["conf"] >= t else max((y[q] for y in T), key=lambda r: r["conf"]))["correct"])
        print(f"   look again only when round 1 is under {t}: {100 * x.mean():.1f}, on {100 * np.mean([T[0][q]['conf'] < t for q in T[0]]):.0f}% of questions")
