"""Statistics shared by the analyses: results loading, question groups (HR-Bench repeats each question 4 times with its options
reordered; all copies of a question must stay together), cluster bootstrap, group-aware dev / held-out split."""
import collections
import json
import os
import random

import numpy as np


def load(*fs):
    R = {}
    for f in fs:
        if os.path.exists(f):
            for line in open(f):
                r = json.loads(line)
                R.setdefault((r["src"], r["arm"]), {})[r["qid"]] = r
    return R


def groups(bench, qids):
    """Lists of question ids that are the same question (HR-Bench: 4 consecutive ids; everything else: one id each)."""
    if bench.startswith("hrbench"):
        g = collections.defaultdict(list)
        for q in qids:
            g[int(q) // 4].append(q)
        return [g[k] for k in sorted(g)]
    return [[q] for q in sorted(qids, key=str)]


def split(gs, seed=0):
    gs = list(gs)
    random.Random(seed).shuffle(gs)
    return gs[:len(gs) // 2], gs[len(gs) // 2:]


def boot(values, n=10000):
    v = np.asarray(values, float)
    i = np.random.default_rng(0).integers(0, len(v), (n, len(v)))
    return 100 * v.mean(), *np.percentile(100 * v[i].mean(1), [2.5, 97.5])


def select(R, arms, q):
    """The answer of the most confident arm."""
    return max((R[k][q] for k in arms), key=lambda r: r["conf"] or 0)
