"""Film in parallel, answer as one. Written before any result of multi.py existed. Merging = mean log-probability of the options (logit averaging).
Main method, fixed: "all films" = 2 places x 4 zoom levels, direct answers. Second: "all films, thinking" = 2 places x 4 sampled reasonings.
Controls: ThinkMerge on the plain photo (4 reasonings), and one film. ZoomBench is the test set for anything chosen on V* / HR-Bench 4K."""
import json
import os

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
M = ("1.2", "1.6", "3", "6")
SETS = {"plain photo": ["photo"], "plain photo, 4 reasonings (ThinkMerge)": [f"think:photo#{k}" for k in range(4)], "one film (pointed spot)": ["ask@1.6"], "pointed spot, 4 zoom levels": [f"ask@{m}" for m in M],
        "2 places, 1 zoom level": ["ask@1.6", "names@1.6"], "all films (main)": [f"{s}@{m}" for s in ("ask", "names") for m in M], "pointed spot, 4 reasonings": [f"think:ask#{k}" for k in range(4)],
        "all films, thinking": [f"think:{s}#{k}" for s in ("ask", "names") for k in range(4)], "everything from films": [f"{s}@{m}" for s in ("ask", "names") for m in M] + [f"think:{s}#{k}" for s in ("ask", "names") for k in range(4)]}


def merge(D, ks, q, how="logit"):
    L = list(D[ks[0]][q]["dist"])
    P = np.array([[max(D[k][q]["dist"][x], 1e-5) for x in L] for k in ks])
    P /= P.sum(1, keepdims=True)
    if how == "vote":
        s = np.bincount(P.argmax(1), minlength=len(L)) + P.mean(0) * 1e-3
    else:
        s = np.log(P).mean(0) if how == "logit" else P.mean(0)
    return float(L[int(s.argmax())] == D[ks[0]][q]["label"])


for b, n in (("_hrbench4k", "hrbench4k"), ("", "vstar"), ("_zoombench", "zoombench")):
    f = f"{Q}{b}_multi.jsonl"
    part = not os.path.exists(f)
    f = f"{Q}{b}_multi.partial.jsonl" if part else f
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
    qs = [q for q in D["photo"] if all(q in x for x in D.values())]
    z = {r["qid"]: r for r in map(json.loads, open(f"{Q}{b}_baselines.jsonl")) if r["method"] == "zoomrefine4"}
    gs = [g for g in S.groups(n, qs) if n == "vstar" or not n.startswith("hr") or len(g) == 4]
    m = lambda fn: np.array([np.mean([fn(q) for q in g]) for g in gs])  # noqa: E731
    BJ = {pl: json.load(open(f"boxes/Qwen3-VL-8B-Instruct/{n + '/' if b else ''}{bf}.json")) for pl, bf in (("ask", "ask_4m"), ("names", "one_4m"))}
    PT = {pl: sum(d.get("tokens", {"": 4217 * len(d["res"])}).values()) / len(d["res"]) for pl, d in BJ.items()}                     # tokens of one pointing call
    zr, one = m(lambda q: z[q]["correct"]), m(lambda q: D["ask@1.6"][q]["correct"])
    print(f"\n{n}{' (PARTIAL)' if part else ''}: {len(gs)} questions | Zoom-Refine {100 * zr.mean():.1f}")
    for s, ks in SETS.items():
        x = m(lambda q: merge(D, ks, q))
        tk = np.mean([sum(D[k][q]["ptok"] + D[k][q].get("written", 0) for k in ks) for q in qs]) + sum(PT[pl] for pl in PT if any(k.split(":")[-1].startswith(pl) for k in ks))   # pointing included
        print(f"  {s:40s} logit {100 * x.mean():5.1f}  prob {100 * m(lambda q: merge(D, ks, q, 'prob')).mean():5.1f}  vote {100 * m(lambda q: merge(D, ks, q, 'vote')).mean():5.1f} | over one film %+.1f [%+.1f, %+.1f] | over Zoom-Refine %+.1f [%+.1f, %+.1f] | {tk / 1000:.1f}k tokens" % (*S.boot(x - one), *S.boot(x - zr)))
