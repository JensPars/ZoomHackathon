"""Is the place the model points at necessary and sufficient? Photo, photo with that place erased, photo with an equally large random place erased,
the film of that place alone, photo + film. usage: python analyze_causal.py"""
import os

import numpy as np

import stats as S


def load(M, b):
    q = f"results/Qwen3-VL-{M}-Instruct{b}"
    if os.path.exists(f"{q}_causal.jsonl"):
        R = S.load(f"{q}_causal.jsonl")
    elif os.path.exists(f"{q}_erase.jsonl") and os.path.exists(f"{q}_erand.jsonl"):
        R = S.load(f"{q}_erase.jsonl", f"{q}_erand.jsonl")
    else:
        return None
    return dict(photo=R[("none", "img4")], erase=R[("ask", "img4+erase")], rand=R[("ask", "img4+erand")], film=R[("ask", "vid")], crops=R[("ask", "crop")], both=R[("ask", "img4+vid")])


def table():
    out = []
    for M in ("8B", "4B", "2B"):
        for b, n in (("", "vstar"), ("_zoombench", "zoombench"), ("_hrbench4k", "hrbench4k")):
            D = load(M, b)
            if D is None:
                continue
            gs = S.groups(n, D["photo"])
            v = {k: np.array([np.mean([x[q]["correct"] for q in g]) for g in gs]) for k, x in D.items()}
            out.append((M, n, len(gs), v))
    return out


if __name__ == "__main__":
    for M, n, k, v in table():
        print(f"{n} {M} ({k} questions): " + "  ".join(f"{a} {100 * x.mean():.1f}" for a, x in v.items()))
        for a, b in (("erase", "rand"), ("rand", "photo"), ("film", "photo"), ("both", "film")):
            print(f"    {a} - {b}: %+.1f [%+.1f, %+.1f]" % S.boot(v[a] - v[b]))
