"""Re-implementations of published zoom methods under our protocol (same model, benchmarks, answer constraint, scoring).

zoomrefine  Zoom-Refine (arXiv 2506.01663): on the 1 MP image the model answers AND gives the box of the region it needs; the
            region is cropped from the full-resolution image (box x 1.2, up to 1 MP); the model then sees the image, the crop and
            its first answer and gives the final answer.
zoomeye     ZoomEye (EMNLP 2025), simplified: per target object a quadtree over the image (children = 4 quadrants with 10%
            overlap, leaves at native resolution); nodes are ranked by existence ("Is there a {o} in the image?") plus latent
            ("Could the {o} be found by zooming in?") confidence, explored best-first; the search stops when the answering
            confidence ("Could you answer the question from this view?") reaches tau (0.6 as in the paper) or after max_steps
            nodes. Answer: full image (1 MP) + the chosen view of each target.
usage: CUDA_VISIBLE_DEVICES=0 python baselines.py --model Qwen/Qwen3-VL-8B-Instruct --bench vstar --methods zoomrefine,zoomeye
"""
import argparse
import heapq
import json
import math
import os
import re
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import render as R  # noqa: E402

HERE = "/work3/monka/Hackt"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--methods", default="zoomrefine,zoomeye")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--orders", type=int, default=1, help="Zoom-Refine only: final answer averaged over this many option orders")
ap.add_argument("--out", default="/work3/monka/Hackt/results")
ap.add_argument("--tau", type=float, default=0.6)
ap.add_argument("--max_steps", type=int, default=12)
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--gpu_util", type=float, default=0.8)
a = ap.parse_args()
mname = a.model.split("/")[-1]
items = bench.load(a.bench, a.n)

from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
llm = LLM(model=a.model, max_model_len=16384, limit_mm_per_prompt={"image": 4, "video": 0}, gpu_memory_utilization=a.gpu_util, seed=0)
TOK = {}


def chat(n_img, text):
    c = [{"type": "image"}] * n_img + [{"type": "text", "text": text}]
    return proc.apply_chat_template([{"role": "user", "content": c}], tokenize=False, add_generation_prompt=True)


def gen(reqs, sps, tag):
    outs = llm.generate(reqs, sps, use_tqdm=False) if reqs else []
    TOK[tag] = TOK.get(tag, 0) + sum(len(o.prompt_token_ids) for o in outs)
    TOK[tag + "_calls"] = TOK.get(tag + "_calls", 0) + len(outs)
    return outs


def fit(img, px):
    return img.resize(R.frame_size(*img.size, min(px, img.size[0] * img.size[1])), Image.LANCZOS)


def answer_sp(it):
    L = tuple(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))
    return (SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=list(L))) if L else
            SamplingParams(temperature=0.0, max_tokens=6, logprobs=1, structured_outputs=StructuredOutputsParams(regex=r"[0-9]{1,3}")))


def conf_of(o):
    c = o.outputs[0]
    if c.logprobs and c.logprobs[0] and c.token_ids and c.token_ids[0] in c.logprobs[0]:
        return math.exp(c.logprobs[0][c.token_ids[0]].logprob)
    return None


def dist_of(o, it):
    """Probability of every option letter at the answer token."""
    d = {}
    for v in (o.outputs[0].logprobs or [{}])[0].values():
        t = (v.decoded_token or "").strip()
        d[t] = d.get(t, 0) + math.exp(v.logprob)
    return {x: round(d.get(x, 0), 6) for x in (it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))}


def quads(text):
    return [[float(v) for v in m] for m in re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text)]


def crop_up(img, box, px=1024 * 1024, margin=1.2):
    W, H = img.size
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    w, h = max(32, (x2 - x1) * margin), max(32, (y2 - y1) * margin)
    w, h = max(w, h / 4), max(h, w / 4)               # at most 4:1, so a degenerate box cannot give a sliver
    v = [max(0, cx - w / 2), max(0, cy - h / 2), min(W, cx + w / 2), min(H, cy + h / 2)]
    c = img.crop(tuple(round(t) for t in v))
    s = min(math.sqrt(px / (c.size[0] * c.size[1])), 4.0, 4096 / max(c.size))
    return c.resize((max(32, round(c.size[0] * s / 32) * 32), max(32, round(c.size[1] * s / 32) * 32)), Image.LANCZOS)


SPY = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)


def pyes(outs):
    ps = []
    for o in outs:
        y = n = 0.0
        for lp in (o.outputs[0].logprobs or [{}])[0].values():
            t = (lp.decoded_token or "").strip().lower()
            y += math.exp(lp.logprob) if t == "yes" else 0.0
            n += math.exp(lp.logprob) if t == "no" else 0.0
        ps.append(y / (y + n) if y + n else 0.0)
    return ps


def zoomrefine(chunk, imgs, px1=1024 * 1024):
    """px1: pixels of the stage-1 image (1 MP, or native <= 4 MP: Qwen3-VL's normal input for these images)."""
    fulls = [fit(im, px1) for im in imgs]
    r1 = [dict(prompt=chat(1, it["text"].rsplit("\n", 1)[0] + '\nAnswer the question and give the bounding box of the image region you '
                         'need to look at, in JSON: {"answer": "<option letter or number>", "bbox_2d": [x1, y1, x2, y2]}'),
               multi_modal_data={"image": [f]}) for it, f in zip(chunk, fulls)]
    o1 = gen(r1, [SamplingParams(temperature=0.0, max_tokens=80)] * len(r1), "zr_stage1")
    r2, meta = [], []
    for it, im, f, o in zip(chunk, imgs, fulls, o1):
        t = o.outputs[0].text
        m = re.search(r'"answer"\s*:\s*"?([^",}]+)', t)
        first = m.group(1).strip() if m else ""
        q = quads(t)
        W, H = im.size
        box = [q[0][0] / 1000 * W, q[0][1] / 1000 * H, q[0][2] / 1000 * W, q[0][3] / 1000 * H] if q else [W * 0.25, H * 0.25, W * 0.75, H * 0.75]
        box = [min(box[0], box[2]), min(box[1], box[3]), max(box[0], box[2]), max(box[1], box[3])]
        cr = crop_up(im, box)
        r2.append(dict(prompt=chat(2, "The first image is the full photo. The second image is an enlarged view of the region selected "
                                   f"for the question. An initial answer was {first}. Check the enlarged view and give the final answer.\n" + it["text"]),
                       multi_modal_data={"image": [f, cr]}))
        meta.append(dict(first=first, box=[round(v) for v in box]))
    if a.orders > 1:                                     # the final question with the options in several orders, probabilities added up (orders.py)
        import orders
        ex = [orders.expand(r["prompt"], a.orders) for r in r2]
        fl = [(j, p, mp) for j, e in enumerate(ex) for p, mp in e]
        oo = gen([dict(r2[j], prompt=p) for j, p, _ in fl], [orders.sp(mp or list(chunk[j]["choices"])) for j, _, mp in fl], "zr_stage2")
        res = []
        for j, mt in enumerate(meta):
            v = [(o, mp or {x: x for x in chunk[j]["choices"]}) for (k, _, mp), o in zip(fl, oo) if k == j]
            p, c, _ = orders.combine([o for o, _ in v], [mp for _, mp in v])
            res.append(dict(pred=p, conf=c, **mt))
        return res
    o2 = gen(r2, [answer_sp(it) for it in chunk], "zr_stage2")
    return [dict(pred=o.outputs[0].text.strip(), conf=conf_of(o), dist=dist_of(o, it), **mt) for o, mt, it in zip(o2, meta, chunk)]


def children(v, stop):
    x1, y1, x2, y2 = v
    w, h = x2 - x1, y2 - y1
    if w <= stop[0] * 1.05 and h <= stop[1] * 1.05:
        return []
    cw, ch = (w / 2 * 1.1 if w > stop[0] * 1.05 else w), (h / 2 * 1.1 if h > stop[1] * 1.05 else h)
    xs = [x1, x2 - cw] if cw < w else [x1]
    ys = [y1, y2 - ch] if ch < h else [y1]
    return [[x, y, x + cw, y + ch] for y in ys for x in xs]


def zoomeye(chunk, imgs, objs, tau=None, min_depth=0):
    """Best-first quadtree search per (question, object), batched across questions: every round each live search expands its
    best node (existence + latent confidence of its children) and checks the answering confidence of that node."""
    S = []
    for qi, (it, im) in enumerate(zip(chunk, imgs)):
        W, H = im.size
        stop = R.frame_size(W, H, 512 * 512)
        for o in objs[qi]:
            S.append(dict(qi=qi, obj=o, stop=stop, heap=[(0.0, 0, [0.0, 0.0, float(W), float(H)])], best=[0.0, 0.0, float(W), float(H)],
                          best_score=-1.0, steps=0, done=False, k=1))
    while True:
        live = [s for s in S if not s["done"] and s["heap"]]
        if not live:
            break
        pops = [(s, heapq.heappop(s["heap"])) for s in live]
        # answering confidence on the popped node (stop rule) and existence + latent confidence of its children (priority)
        ans_reqs = [dict(prompt=chat(1, f'Question: {chunk[s["qi"]]["q"]}\nCould you answer the question based on this image? Answer yes or no.'),
                         multi_modal_data={"image": [fit(imgs[s["qi"]].crop(tuple(round(t) for t in v)), 1024 * 1024)]}) for s, (_, _, v) in pops]
        pa = pyes(gen(ans_reqs, SPY, "ze_answering"))
        kid_jobs = []
        for (s, (negp, _, v)), p in zip(pops, pa):
            s["steps"] += 1
            if -negp > s["best_score"]:
                s["best"], s["best_score"] = v, -negp
            depth = s.setdefault("depth", {}).get(tuple(v), 0)
            if p >= (tau if tau is not None else a.tau) and depth >= min_depth:   # confident enough to answer from this view
                s["best"], s["done"] = v, True
                continue
            if s["steps"] >= a.max_steps:
                s["done"] = True
                continue
            for c in children(v, s["stop"]):
                s["depth"][tuple(c)] = depth + 1
                kid_jobs.append((s, c))
        img_of = lambda s, c: fit(imgs[s["qi"]].crop(tuple(round(t) for t in c)), 1024 * 1024)
        ex = pyes(gen([dict(prompt=chat(1, f'Is there a {s["obj"]} in the image? Answer yes or no.'), multi_modal_data={"image": [img_of(s, c)]})
                       for s, c in kid_jobs], SPY, "ze_existence"))
        la = pyes(gen([dict(prompt=chat(1, f'According to common sense, could the {s["obj"]} be found if you zoomed into this image? Answer yes or no.'),
                            multi_modal_data={"image": [img_of(s, c)]}) for s, c in kid_jobs], SPY, "ze_latent"))
        for (s, c), e, l in zip(kid_jobs, ex, la):
            s["k"] += 1
            heapq.heappush(s["heap"], (-(e + l) / 2, s["k"], c))
    views = {}
    for s in S:
        views.setdefault(s["qi"], []).append(s["best"])
    fulls = [fit(im, 1024 * 1024) for im in imgs]
    reqs = []
    for qi, (it, im, f) in enumerate(zip(chunk, imgs, fulls)):
        vs = views.get(qi, [])[:2]
        crops = [fit(im.crop(tuple(round(t) for t in v)), 1024 * 1024) for v in vs]
        reqs.append(dict(prompt=chat(1 + len(crops), "The first image is the full photo. The next image(s) show the regions found by a "
                                     "search for the objects the question asks about.\n" + it["text"]), multi_modal_data={"image": [f] + crops}))
    outs = gen(reqs, [answer_sp(it) for it in chunk], "ze_answer")
    return [dict(pred=o.outputs[0].text.strip(), conf=conf_of(o), views=[[round(t) for t in v] for v in views.get(qi, [])[:2]])
            for qi, o in enumerate(outs)]


# object lists: reuse the model's own extraction saved by refine_loc.py (one-shot run on the same benchmark)
bd = f"{HERE}/boxes/{mname}" + (f"/{a.bench}" if a.bench != "vstar" else "")
OBJ = {q: v["objs"] for q, v in json.load(open(f"{bd}/one_4m.json"))["res"].items()} if "zoomeye" in a.methods else {}
out_rows, t0 = [], time.time()
for meth in a.methods.split(","):
    TOK.clear()
    t1 = time.time()
    CK = ckpt.Ckpt(f"{a.out}/{mname}_{a.bench}_baseline_{meth}", dict(model=a.model, bench=a.bench, n=a.n, tau=a.tau, max_steps=a.max_steps, meth=meth, **({"orders": a.orders} if a.orders > 1 else {})))
    TOK.update(CK.extra.get("tok", {}))
    todo = [it for it in items if it["qid"] not in CK.done]
    for c0 in range(0, len(todo), a.chunk):
        chunk = todo[c0:c0 + a.chunk]
        imgs = [Image.open(it["path"]).convert("RGB") for it in chunk]
        objs_ = [OBJ.get(it["qid"], [])[:2] for it in chunk]
        res = (zoomrefine(chunk, imgs) if meth == "zoomrefine" else zoomrefine(chunk, imgs, 4 * 1024 * 1024) if meth == "zoomrefine4" else
               zoomeye(chunk, imgs, objs_, tau=0.8, min_depth=1) if meth == "zoomeye_d1" else zoomeye(chunk, imgs, objs_))
        CK.add([dict(method=meth, qid=it["qid"], cat=it["cat"], label=it["label"], correct=int(r["pred"] == it["label"]), **r) for it, r in zip(chunk, res)],
               [it["qid"] for it in chunk], dict(tok=dict(TOK)))
        print(f"  [{time.time() - t1:.0f}s] {meth}: {len(CK.done)}/{len(items)}", flush=True)
    rows = CK.rows
    if a.orders > 1:                                     # kept next to the normal run under its own name
        meth = f"{meth}_o{a.orders}"
        rows = [dict(r, method=meth) for r in rows]
    out_rows += rows
    calls = sum(v for k, v in TOK.items() if k.endswith("_calls")) / len(items)
    toks = sum(v for k, v in TOK.items() if not k.endswith("_calls")) / len(items)
    print(f"{mname} {a.bench} {meth}: accuracy {100 * np.mean([r['correct'] for r in rows]):.1f}  calls/q {calls:.1f}  prompt tok/q {toks:.0f}  "
          f"{time.time() - t1:.0f}s", flush=True)
    fn = f"{a.out}/{mname}" + (f"_{a.bench}" if a.bench != "vstar" else "") + "_baselines.jsonl"
    keep = [r for r in map(json.loads, open(fn)) if r["method"] != meth] if os.path.exists(fn) else []
    with open(fn, "w") as f:                            # saved after every method; other methods' rows are kept
        for r in keep + rows:
            f.write(json.dumps(r) + "\n")
    CK.finish()
