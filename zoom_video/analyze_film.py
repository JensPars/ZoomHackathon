"""One method for every question (the model picks zoom or count) against the two specialists and the rivals."""
import json
import os

import numpy as np

import stats as S

Q = "results/Qwen3-VL-8B-Instruct"
c = lambda D, qs: np.array([D[q]["correct"] for q in qs], float)  # noqa: E731
for b, n in (("_pixmocount", "pixmocount"), ("_zoombench", "zoombench"), ("", "vstar")):
    if not os.path.exists(f"{Q}{b}_film.jsonl"):
        continue
    F = S.load(f"{Q}{b}_film.jsonl")
    B = json.load(open(f"boxes/Qwen3-VL-8B-Instruct/{n + '/' if b else ''}film_4m.json"))["res"]
    qs = sorted(F[("film", "vid")])
    print(f"\n{n}: {len(qs)} questions, picked 'count' on {100 * np.mean([B[q]['mode'] == 'count' for q in qs]):.1f}%")
    if n == "pixmocount":
        ref = {"count specialist": S.load(f"{Q}{b}_count2.jsonl")[("inst", "vid")], "best plain photo": S.load(f"{Q}{b}_upsample.jsonl")[("none", "imgup4")]}
    else:
        ref = {"zoom specialist": S.load(f"{Q}{b}_askbig.jsonl")[("ask", "img4+vid")], "best plain photo": (S.load(f"{Q}{b}_upsample.jsonl") or S.load(f"{Q}{b}_loc.jsonl"))[("none", "imgup16")],
               "Zoom-Refine": {r["qid"]: r for r in map(json.loads, open(f"{Q}{b}_baselines.jsonl")) if r["method"] == "zoomrefine4"}}
    for k in (("film", "vid"), ("film", "img4+vid")):
        print(f"  {'film only' if k[1] == 'vid' else 'photo + film':13s} {100 * c(F[k], qs).mean():.1f}" + "".join(f" | vs {r} ({100 * c(D, qs).mean():.1f}) %+.1f [%+.1f, %+.1f]" % S.boot(c(F[k], qs) - c(D, qs)) for r, D in ref.items()))
