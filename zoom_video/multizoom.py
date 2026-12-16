"""Answer, point at several regions, show many different zoom tours, combine the answers (V* layout benchmarks).

Call 1 (photo at --photo_px): the model gives a first answer and up to --k regions worth a closer look, as JSON
{"answer": "<letter>", "regions": [[x1, y1, x2, y2], ...]} (the prompt of apz.py, asking for more regions).
Then several tours of the same photo, one call each (photo + tour video -> probability of each option letter):
  base    the first two regions, as in apz.py (whole photo -> A -> both -> B)
  rev     the same two regions in the other order
  tight / wide   the base tour with less / more context around each region (margin 1.2 / 2.4 instead of 1.6)
  all     one longer tour through the first four regions (3 or more regions)
  pairXY  tours of region X then region Y among the first three regions
Questions with one region get base, tight and wide. Final answer = the option with the highest probability averaged
over the tours. Also answered: the photo alone (base). Every tour's probabilities are saved, so subsets of the tours
and other ways of combining them are scored from the same run. --regions_alone 1 adds the earlier variant (one zoom
per region, averaged).
usage: CUDA_VISIBLE_DEVICES=0 python multizoom.py --model Qwen/Qwen3-VL-8B-Instruct --data <bench> --out <dir>
"""
import argparse
import json
import math
import os
import re
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--data", required=True, help="benchmark folder in V* layout (V* itself, or prep_treebench.py output)")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0, help="first n questions (0 = all)")
ap.add_argument("--k", type=int, default=6, help="regions asked for, at most")
ap.add_argument("--tours", type=int, default=8, help="tours per question, at most")
ap.add_argument("--regions_alone", type=int, default=0, help="1: also zoom on every region by itself and average those answers")
ap.add_argument("--photo_px", type=int, default=4 * 1024 * 1024, help="the photo is resized (also enlarged) to this many pixels, for every call")
ap.add_argument("--frame_px", type=int, default=1024 * 1024)
ap.add_argument("--max_frames", type=int, default=8)
ap.add_argument("--max_up", type=float, default=4.0)
ap.add_argument("--chunk", type=int, default=24, help="questions handled together")
ap.add_argument("--req_chunk", type=int, default=24, help="requests built and sent per vLLM call (bounds CPU memory)")
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--suffix", default="")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
tag = f"{a.model.rstrip('/').split('/')[-1]}_{os.path.basename(a.data.rstrip('/'))}" + (f"_n{a.n}" if a.n else "") + a.suffix
ASK = (f"\nAnswer the question, and give the bounding box of every image region worth a closer look to be sure: each object the question "
       f"mentions, and any other place where the answer could be (at most {a.k} regions, most important first), as compact JSON: "
       '{"answer":"<option letter>","regions":[[x1,y1,x2,y2]]}')
DESC = ("The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on "
        "the part(s) that matter for the question.\n")


def load():
    out = []
    for line in open(f"{a.data}/test_questions.jsonl"):
        d = json.loads(line)
        ann = json.load(open(f"{a.data}/{d['image'].replace('.jpg', '.json')}"))
        out.append(dict(qid=d["question_id"], path=f"{a.data}/{d['image']}", text=d["text"], label=d["label"], cat=d["category"],
                        gt=[[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]],
                        letters=d.get("letters") or re.findall(r"^\(([A-K])\)", d["text"], re.M)))
    return out[:a.n] if a.n else out


from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
ABS_COORDS = any(k in a.model for k in ("Qwen2.5-VL", "Qwen2-VL"))   # these ground in resized-image pixels, not 0-1000
if ABS_COORDS:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402
    IP = proc.image_processor
    IP_MIN = getattr(IP, "min_pixels", None) or IP.size["shortest_edge"]
    IP_MAX = getattr(IP, "max_pixels", None) or IP.size["longest_edge"]
llm = LLM(model=a.model, max_model_len=16384, limit_mm_per_prompt={"image": 1, "video": 1}, gpu_memory_utilization=a.gpu_util, seed=0)
SP_READ = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
SP_ASK = SamplingParams(temperature=0.0, max_tokens=40 + 30 * a.k, logprobs=20)
CALLS, TOK = {}, {}


def box_scale(im):
    if not ABS_COORDS:
        return 1000.0, 1000.0
    Hr, Wr = smart_resize(im.size[1], im.size[0], factor=IP.patch_size * IP.merge_size, min_pixels=IP_MIN, max_pixels=IP_MAX)
    return float(Wr), float(Hr)


def prompt(kinds, text):
    return proc.apply_chat_template([{"role": "user", "content": [{"type": k} for k in kinds] + [{"type": "text", "text": text}]}],
                                    tokenize=False, add_generation_prompt=True)


def gen(jobs, make, sp, key):
    """Build and run requests a.req_chunk at a time; outputs in job order."""
    for c in range(0, len(jobs), a.req_chunk):
        reqs = [make(*j) if isinstance(j, tuple) else make(j) for j in jobs[c:c + a.req_chunk]]
        outs = llm.generate(reqs, sp, use_tqdm=False)
        CALLS[key] = CALLS.get(key, 0) + len(reqs)
        TOK[key] = TOK.get(key, 0) + sum(len(o.prompt_token_ids) for o in outs)
        yield from outs


def letter_probs(top, letters):
    """P(letter) from one position's top-20 logprobs, renormalised over the options (uniform if none is in the top 20)."""
    p = dict.fromkeys(letters, 0.0)
    for lp in (top or {}).values():
        t = (lp.decoded_token or "").strip(' "(')
        if t in p:
            p[t] += math.exp(lp.logprob)
    s = sum(p.values())
    return {k: (v / s if s > 0 else 1 / len(p)) for k, v in p.items()}, s


def first_answer(o, letters):
    """Letter distribution at the position where the first call writes its answer letter."""
    for t, top in zip(o.outputs[0].token_ids, o.outputs[0].logprobs or []):
        if t in top and (top[t].decoded_token or "").strip(' "(') in letters:
            return letter_probs(top, letters)
    return {k: 1 / len(letters) for k in letters}, 0.0


def iou(b, g):
    ix, iy = max(0, min(b[2], g[2]) - max(b[0], g[0])), max(0, min(b[3], g[3]) - max(b[1], g[1]))
    inter = ix * iy
    return inter / max(1e-9, (b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter)


def regions(text, im, photo):
    """Boxes of the first call's reply in original-image pixels, near-duplicates dropped."""
    W, H = im.size
    sx, sy = box_scale(photo)
    out = []
    for q in re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text):
        x1, y1, x2, y2 = map(float, q)
        b = [max(0, min(x1, x2) / sx * W), max(0, min(y1, y2) / sy * H), min(W, max(x1, x2) / sx * W), min(H, max(y1, y2) / sy * H)]
        if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and all(iou(b, o) < 0.7 for o in out):
            out.append(b)
    return out[:a.k]


def tours(r):
    """[(name, boxes, margin, max_frames)]: the tours for a question whose regions are r (most important first)."""
    out = [("base", r[:2], 1.6, a.max_frames)]
    if len(r) >= 2:
        out.append(("rev", [r[1], r[0]], 1.6, a.max_frames))
    out += [("tight", r[:2], 1.2, a.max_frames), ("wide", r[:2], 2.4, a.max_frames)]
    if len(r) >= 3:
        out.append(("all", r[:4], 1.6, 2 * a.max_frames))
        out += [(f"pair{i + 1}{j + 1}", [r[i], r[j]], 1.6, a.max_frames) for i, j in ((0, 2), (1, 2), (2, 0), (2, 1))]
    return out[:a.tours]


def zoom_req(it, im, photo, boxes, margin=1.6, max_frames=0):
    script = R.zoom_script(boxes) if len(boxes) <= 2 else [{"box": None, "hold": 1}] + [{"box": b, "hold": 2} for b in boxes]
    fr = R.render(im, script, a.frame_px, max_frames=max_frames or a.max_frames, max_up=a.max_up, margin=margin)
    vm = {"fps": 2.0, "duration": len(fr) / 2.0, "total_num_frames": len(fr), "frames_indices": list(range(len(fr))),
          "video_backend": "opencv", "do_sample_frames": False}
    return dict(prompt=prompt(["image", "video"], DESC + it["text"]),
                multi_modal_data={"image": [photo], "video": [(np.stack([np.asarray(f) for f in fr]), vm)]})


def covers(im, b, g):
    """Is the centre of annotated box g inside the view the zoom on box b ends on?"""
    W, H = im.size
    fw, fh = R.frame_size(W, H, a.frame_px)
    cx, cy, w, h = R.to_cam(b, W, H, fw / fh, 1.6, fw / a.max_up)
    return abs((g[0] + g[2]) / 2 - cx) <= w / 2 and abs((g[1] + g[3]) / 2 - cy) <= h / 2


rd = lambda p: {k: round(v, 4) for k, v in p.items()}  # noqa: E731
items = load()
rows, t0 = [], time.time()
for c0 in range(0, len(items), a.chunk):
    chunk = items[c0:c0 + a.chunk]
    ims = [Image.open(it["path"]).convert("RGB") for it in chunk]
    ph = [im.resize(R.frame_size(*im.size, a.photo_px), Image.LANCZOS) for im in ims]
    idx = list(range(len(chunk)))
    base = [letter_probs((o.outputs[0].logprobs or [{}])[0], chunk[i]["letters"]) for i, o in
            zip(idx, gen(idx, lambda i: dict(prompt=prompt(["image"], chunk[i]["text"]), multi_modal_data={"image": [ph[i]]}), SP_READ, "base"))]
    o1 = list(gen(idx, lambda i: dict(prompt=prompt(["image"], chunk[i]["text"].rsplit("\n", 1)[0] + ASK), multi_modal_data={"image": [ph[i]]}), SP_ASK, "ask"))
    first = [first_answer(o, chunk[i]["letters"]) for i, o in zip(idx, o1)]
    regs = [regions(o.outputs[0].text, ims[i], ph[i]) for i, o in zip(idx, o1)]
    found = [bool(r) for r in regs]
    regs = [r or [[im.size[0] * .25, im.size[1] * .25, im.size[0] * .75, im.size[1] * .75]] for r, im in zip(regs, ims)]   # nothing parsed: centre half
    tr = [tours(regs[i]) for i in idx]
    tjobs = [(i, j) for i in idx for j in range(len(tr[i]))]
    tp = {}
    for (i, j), o in zip(tjobs, gen(tjobs, lambda i, j: zoom_req(chunk[i], ims[i], ph[i], *tr[i][j][1:]), SP_READ, "tour")):
        tp[(i, j)] = letter_probs((o.outputs[0].logprobs or [{}])[0], chunk[i]["letters"])
    jobs = [(i, j) for i in idx for j in range(len(regs[i]))] if a.regions_alone else []
    per = {}
    for (i, j), o in zip(jobs, gen(jobs, lambda i, j: zoom_req(chunk[i], ims[i], ph[i], [regs[i][j]]), SP_READ, "zoom")):
        per[(i, j)] = letter_probs((o.outputs[0].logprobs or [{}])[0], chunk[i]["letters"])
    for i, it in enumerate(chunk):
        rp = [per.get((i, j), ({}, 0.0)) for j in range(len(regs[i]))]
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], letters=it["letters"], found=found[i], out1=o1[i].outputs[0].text,
                         base=rd(base[i][0]), first=rd(first[i][0]), first_mass=round(first[i][1], 3),
                         tours=[dict(name=t[0], margin=t[2], nboxes=len(t[1]), probs=rd(tp[(i, j)][0]), mass=round(tp[(i, j)][1], 3)) for j, t in enumerate(tr[i])],
                         regions=[dict(box=[round(v) for v in b], probs=rd(p), mass=round(m, 3), hit=[covers(ims[i], b, g) for g in it["gt"]])
                                  for b, (p, m) in zip(regs[i], rp)]))
    print(f"[{time.time() - t0:.0f}s] {c0 + len(chunk)}/{len(items)} questions  calls {dict(CALLS)}", flush=True)


# ---------------------------------------------------------------- combine and score
def avg(ps, geo=False):
    ks = list(ps[0])
    v = {k: (math.exp(np.mean([math.log(max(p[k], 1e-6)) for p in ps])) if geo else float(np.mean([p[k] for p in ps]))) for k in ks}
    s = sum(v.values())
    return {k: x / s for k, x in v.items()}


top = lambda p: max(p, key=p.get)  # noqa: E731
T = lambda r, names=None: [t["probs"] for t in r["tours"] if names is None or t["name"] in names] or [r["tours"][0]["probs"]]  # noqa: E731
COMB = {
    "base": lambda r: r["base"],
    "first": lambda r: r["first"],
    "tour": lambda r: r["tours"][0]["probs"],
    "tours": lambda r: avg(T(r)),
    "tours+base": lambda r: avg(T(r) + [r["base"]]),
    "base+rev": lambda r: avg(T(r, ("base", "rev"))),
    "margins": lambda r: avg(T(r, ("base", "tight", "wide"))),
    "2regions": lambda r: avg(T(r, ("base", "rev", "tight", "wide"))),
    "product": lambda r: avg(T(r), geo=True),
    "maxconf": lambda r: max(T(r), key=lambda p: max(p.values())),
    "vote": lambda r: avg([{k: float(k == top(p)) for k in p} for p in T(r)] + [{k: 1e-3 * v for k, v in avg(T(r)).items()}]),
}
NOTE = {"base": "photo alone", "first": "answer given in the pointing call", "tour": "answer-point-zoom: the base tour alone",
        "tours": "THIS METHOD: average over all tours", "tours+base": "average over all tours and the photo-alone answer",
        "base+rev": "average of the base tour and its reverse", "margins": "average of the base tour at three margins",
        "2regions": "average of the tours that use only the first two regions", "product": "geometric mean over all tours",
        "maxconf": "answer of the most confident tour", "vote": "majority vote of the tours (ties: mean)"}
if a.regions_alone:
    COMB["regions"] = lambda r: avg([x["probs"] for x in r["regions"]])
    NOTE["regions"] = "average of one zoom per region (the earlier variant)"
for r in rows:
    r["pred"] = {k: top(f(r)) for k, f in COMB.items()}
    r["correct"] = {k: int(v == r["label"]) for k, v in r["pred"].items()}
    r["conf"] = {k: round(max(f(r).values()), 4) for k, f in COMB.items()}
with open(f"{a.out}/{tag}_multizoom.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
nq = len(rows)
PT = {"base": TOK.get("base", 0), "first": TOK.get("ask", 0), "regions": TOK.get("ask", 0) + TOK.get("zoom", 0)}
with open(f"{a.out}/{tag}_multizoom_rows.jsonl", "w") as f:   # vstar_zoom.py row format, for score_treebench.py
    for k in COMB:
        for r in rows:
            f.write(json.dumps(dict(arm=k, src="none", qid=r["qid"], cat=r["cat"], label=r["label"], pred=r["pred"][k], correct=r["correct"][k],
                                    ptok=PT.get(k, TOK.get("ask", 0) + TOK.get("tour", 0)) / nq)) + "\n")


def mcnemar(x, y):  # exact two-sided p on discordant pairs
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


acc = lambda k, rs=rows: 100 * np.mean([r["correct"][k] for r in rs])  # noqa: E731
nreg = [len(r["regions"]) for r in rows]
lines = [f"# {a.model}  {os.path.basename(a.data.rstrip('/'))} n={nq}  k<={a.k} photo_px={a.photo_px} frame_px={a.frame_px} max_frames={a.max_frames} max_up={a.max_up}",
         f"{'answer':10s} {'acc':>6s} {'d_base':>6s} {'p':>6s} {'d_tour':>6s} {'p':>6s} {'conf':>5s}  what"]
xb, xt = [r["correct"]["base"] for r in rows], [r["correct"]["tour"] for r in rows]
for k in COMB:
    x = [r["correct"][k] for r in rows]
    lines.append(f"{k:10s} {acc(k):6.1f} {acc(k) - acc('base'):+6.1f} {mcnemar(x, xb):6.3f} {acc(k) - acc('tour'):+6.1f} {mcnemar(x, xt):6.3f} "
                 f"{np.mean([r['conf'][k] for r in rows]):5.2f}  {NOTE[k]}")
lines.append(f"regions per question: mean {np.mean(nreg):.2f}, " + " ".join(f"{k}:{nreg.count(k)}" for k in sorted(set(nreg)))
             + f"; none parsed (centre box used) on {nq - sum(r['found'] for r in rows)} questions")
nt = [len(r["tours"]) for r in rows]
lines.append(f"tours per question: mean {np.mean(nt):.2f}, " + " ".join(f"{k}:{nt.count(k)}" for k in sorted(set(nt))))
names = []
for r in rows:
    names += [t["name"] for t in r["tours"] if t["name"] not in names]
lines.append("each tour alone (on the questions that have it): " + "  ".join(
    f"{n} {100 * np.mean([top(t['probs']) == r['label'] for r in rows for t in r['tours'] if t['name'] == n]):.1f} (n={sum(t['name'] == n for r in rows for t in r['tours'])})" for n in names))
lines.append("average over the first n tours: " + "  ".join(
    f"n={n} {100 * np.mean([top(avg([t['probs'] for t in r['tours'][:n]])) == r['label'] for r in rows]):.1f}" for n in range(1, a.tours + 1)))
for lab, rs in (("1 region", [r for r in rows if len(r["regions"]) == 1]), ("2 regions", [r for r in rows if len(r["regions"]) == 2]),
                ("3+ regions", [r for r in rows if len(r["regions"]) >= 3])):
    if rs:
        lines.append(f"questions with {lab:10s} n={len(rs):3d}: tours {acc('tours', rs):5.1f}  tour {acc('tour', rs):5.1f}  base {acc('base', rs):5.1f}")
for cat in sorted({r["cat"] for r in rows}):
    rs = [r for r in rows if r["cat"] == cat]
    lines.append(f"  {cat:34s} n={len(rs):3d}  tours {acc('tours', rs):5.1f}  tour {acc('tour', rs):5.1f}  base {acc('base', rs):5.1f}")
lines.append("calls per question: " + "  ".join(f"{k} {v / nq:.1f}" for k, v in CALLS.items()) + "; prompt tokens per question: "
             + "  ".join(f"{k} {v / nq:.0f}" for k, v in TOK.items()))
lines.append(f"wall time {time.time() - t0:.0f}s")
open(f"{a.out}/{tag}_multizoom_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
