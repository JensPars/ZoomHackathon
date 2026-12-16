"""Does a 16 MP photo for pointing and answering help? Final method with it (pf.py suffix _sharp) against the final method without (suffix _think), questions both have."""
import json
import os
import sys

import numpy as np

import route as R
import stats as S

K = ["A", "think:photo#0", "think:A#0"]


def rows(b, s):
    p = f"results/Qwen3-VL-8B-Instruct_pf_{b}_{s}"
    part, D, box = not os.path.exists(p + ".jsonl"), {}, {}
    for line in open(p + (".partial.jsonl" if part else ".jsonl")):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            break
        if "arm" in r:
            D.setdefault(r["arm"], {})[r["qid"]] = r
            if "A" in r:
                box[r["qid"]] = r["A"] or r["N"]
    return D, box, part


for b in sys.argv[1:] or ("hrbench4k", "vstar", "zoombench"):
    (N, nb, part), (O, ob, _) = rows(b, "sharp"), rows(b, "think")
    qs = [q for q in O["photo"] if all(q in N.get(k, {}) for k in ["photo"] + K) and all(q in O[k] for k in K)]
    gs = [g for g in S.groups(b, qs) if not b.startswith("hr") or len(g) == 4]
    m = lambda f: np.array([np.mean([f(q) for q in g]) for g in gs])  # noqa: E731
    fin = lambda D, box: m(lambda q: R.merge(D, K if len(box[q]) >= 2 else ["A"], q))  # noqa: E731
    print(f"{b}{' (PARTIAL)' if part else ''}: {len(gs)} questions")
    for n, a, c in (("photo alone", m(lambda q: N["photo"][q]["correct"]), m(lambda q: O["photo"][q]["correct"])), ("photo + film", m(lambda q: N["A"][q]["correct"]), m(lambda q: O["A"][q]["correct"])), ("final method", fin(N, nb), fin(O, ob))):
        print(f"   {n:14s} 16 MP {100 * a.mean():5.1f} | 4 MP {100 * c.mean():5.1f} | difference %+.1f [%+.1f, %+.1f]" % S.boot(a - c))
