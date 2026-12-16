"""Iterative box localization for V* (no oracle): the model names the objects it must find, then localizes each one,
optionally refining the box by zooming in step by step (view <- lam * expand(box) + (1 - lam) * view), with several
candidates kept on a stack and the best leaf picked by a yes/no "is there a <object>" check.

Strategies (comma list, run in one process; each saves boxes/<model>/<name>.json):
  one@P                     one shot on the full image rendered at P pixels (1m, 4m)
  ref@P:lam:K               refine the first box K rounds
  tree@P:lam:K:B            keep the first B boxes as stack entries, refine each K rounds, pick the leaf with the highest P(yes)
  tiles@P:lam:K:T           seeds = first B=2 full-image boxes + one box in each of the T tiles (native-res snake views)
                            with the highest P(yes); refine each, pick the best leaf
usage: CUDA_VISIBLE_DEVICES=0 python refine_loc.py --model Qwen/Qwen3-VL-8B-Instruct --strategies one@1m,one@4m,ref@1m:0.5:3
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

RAW = "/work3/monka/TTAugV2/data/vstar_raw"
HERE = "/work3/monka/Hackt"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--data", default=RAW, help="benchmark folder in V* layout (V* itself, or prep_treebench.py output)")
ap.add_argument("--out", default=HERE, help="boxes are saved to <out>/boxes/<model>/")
ap.add_argument("--strategies", default="one@1m")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--view_px", type=int, default=1024 * 1024, help="pixels of a refinement view")
ap.add_argument("--max_up", type=float, default=3.0, help="largest upsampling of a refinement view")
ap.add_argument("--margin", type=float, default=3.0, help="zoom target = box x margin (min side --min_side)")
ap.add_argument("--min_side", type=float, default=160.0)
ap.add_argument("--tile_mag", type=float, default=1.0, help="tiles = snake views of width frame_width / tile_mag (1 = native-res 640 px views)")
ap.add_argument("--tile_px", type=int, default=512 * 512, help="pixels a tile is rendered at for the yes/no check")
ap.add_argument("--tag", default="", help="appended to the saved file names")
ap.add_argument("--gpu_util", type=float, default=0.8)
ap.add_argument("--req_chunk", type=int, default=512, help="requests built and sent per vLLM call (bounds CPU memory)")
a = ap.parse_args()
PX = {"1m": 1024 * 1024, "4m": 4 * 1024 * 1024}
mname = a.model.split("/")[-1]
os.makedirs(f"{a.out}/boxes/{mname}", exist_ok=True)


def load():
    out = []
    for line in open(f"{a.data}/test_questions.jsonl"):
        d = json.loads(line)
        ann = json.load(open(f"{a.data}/{d['image'].replace('.jpg', '.json')}"))
        out.append(dict(qid=d["question_id"], path=f"{a.data}/{d['image']}", q=d.get("question", d["text"].split("\n")[0]), cat=d["category"],
                        gt=[[x, y, x + w, y + h] for x, y, w, h in ann["bbox"]]))
    return out[:a.n] if a.n else out


items = load()
imgs = [Image.open(it["path"]).convert("RGB") for it in items]

from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
ABS_COORDS = any(k in a.model for k in ("Qwen2.5-VL", "Qwen2-VL"))   # these ground in resized-image pixels, not 0-1000
if ABS_COORDS:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402
    IP = proc.image_processor
    IP_MIN = getattr(IP, "min_pixels", None) or IP.size["shortest_edge"]
    IP_MAX = getattr(IP, "max_pixels", None) or IP.size["longest_edge"]
    print(f"absolute box coordinates: factor {IP.patch_size * IP.merge_size}, pixels {IP_MIN}..{IP_MAX}", flush=True)
llm = LLM(model=a.model, max_model_len=16384, limit_mm_per_prompt={"image": 1, "video": 0},
          gpu_memory_utilization=a.gpu_util, seed=0)
SP_LOC = SamplingParams(temperature=0.0, max_tokens=200)
SP_YN = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
SP_OBJ = SamplingParams(temperature=0.0, max_tokens=60)
CALLS, TOK = {}, {}


def chat(text, image=True):
    content = ([{"type": "image"}] if image else []) + [{"type": "text", "text": text}]
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def view_size(v, px):
    """Size (W, H) a view is rendered at: about px pixels, sides multiple of 32, upsampling <= max_up."""
    w, h = max(1.0, v[2] - v[0]), max(1.0, v[3] - v[1])
    s = min(math.sqrt(px / (w * h)), a.max_up)
    return max(256, round(w * s / 32) * 32), max(256, round(h * s / 32) * 32)


def render_view(img, v, px):
    """Crop view v = [x1, y1, x2, y2] of the original and resize it to view_size(v, px)."""
    return img.crop((round(v[0]), round(v[1]), round(v[2]), round(v[3]))).resize(view_size(v, px), Image.LANCZOS)


def box_scale(v, px):
    """What the model's box coordinates are relative to. Qwen3-VL: 0-1000 on each axis. Qwen2-VL / Qwen2.5-VL: absolute
    pixels of the image after the processor's smart_resize (sides snapped to patch x merge = 28 px)."""
    if not ABS_COORDS:
        return 1000.0, 1000.0
    W, H = view_size(v, px)
    Hr, Wr = smart_resize(H, W, factor=IP.patch_size * IP.merge_size, min_pixels=IP_MIN, max_pixels=IP_MAX)
    return float(Wr), float(Hr)


def gen(reqs, sp, tag):
    CALLS[tag] = CALLS.get(tag, 0) + len(reqs)
    outs = llm.generate(reqs, sp, use_tqdm=False) if reqs else []
    TOK[tag] = TOK.get(tag, 0) + sum(len(o.prompt_token_ids) for o in outs)
    return outs


def quads(text):
    return [[float(v) for v in m] for m in
            re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", text)]


def gen_chunked(jobs, make, sp, tag):
    """Build and run requests a.req_chunk at a time, so the rendered views never all sit in memory at once
    (the tile check alone is ~20k views on TreeBench). Outputs come back in job order, as with gen."""
    for c in range(0, len(jobs), a.req_chunk):
        yield from gen([make(*j) for j in jobs[c:c + a.req_chunk]], sp, tag)


def localize(jobs, px):
    """jobs: [(item index, view, object)] -> list of box lists (original-image pixels), in the model's order."""
    make = lambda i, v, o: dict(prompt=chat(f'Locate the {o} in the image. Output its bounding box in JSON format: '
                                            f'[{{"bbox_2d": [x1, y1, x2, y2], "label": "{o}"}}]. If there are several, output all of them.'),
                                multi_modal_data={"image": [render_view(imgs[i], v, px)]})
    out = []
    for (i, v, o), r in zip(jobs, gen_chunked(jobs, make, SP_LOC, "loc")):
        vw, vh = v[2] - v[0], v[3] - v[1]
        sx, sy = box_scale(v, px)
        bs = []
        for x1, y1, x2, y2 in quads(r.outputs[0].text):
            b = [v[0] + min(x1, x2) / sx * vw, v[1] + min(y1, y2) / sy * vh, v[0] + max(x1, x2) / sx * vw, v[1] + max(y1, y2) / sy * vh]
            b = [max(v[0], b[0]), max(v[1], b[1]), min(v[2], b[2]), min(v[3], b[3])]
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                bs.append(b)
        out.append(bs)
    return out


def p_yes(jobs, px):
    """jobs: [(item index, view, object)] -> P(yes) of 'Is there a <object> in this image?' (yes / (yes + no))."""
    make = lambda i, v, o: dict(prompt=chat(f"Is there a {o} in this image? Answer yes or no."),
                                multi_modal_data={"image": [render_view(imgs[i], v, px)]})
    out = []
    for r in gen_chunked(jobs, make, SP_YN, "yn"):
        y = n = 0.0
        for lp in (r.outputs[0].logprobs or [{}])[0].values():
            t = (lp.decoded_token or "").strip().lower()
            y += math.exp(lp.logprob) if t == "yes" else 0.0
            n += math.exp(lp.logprob) if t == "no" else 0.0
        out.append(y / (y + n) if y + n > 0 else 0.0)
    return out


def objects():
    reqs = [dict(prompt=chat(f"Question about an image: {it['q']}\nWhich objects must be found in the image to answer this "
                             'question? Reply only with a JSON list of short object names, e.g. ["red car"] or ["cup", "table"].',
                             image=False)) for it in items]
    out = []
    for it, r in zip(items, gen(reqs, SP_OBJ, "obj")):
        t = r.outputs[0].text
        try:
            o = [str(x).strip() for x in json.loads(t[t.index("["):t.rindex("]") + 1]) if str(x).strip()]
        except Exception:
            o = re.findall(r'"([^"]+)"', t)
        out.append(o[:2] or [it["q"].rstrip("?")])
    return out


def full_view(i):
    W, H = imgs[i].size
    return [0.0, 0.0, float(W), float(H)]


def expand(i, b):
    W, H = imgs[i].size
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    w, h = min(W, max((b[2] - b[0]) * a.margin, a.min_side)), min(H, max((b[3] - b[1]) * a.margin, a.min_side))
    x1, y1 = min(max(0, cx - w / 2), W - w), min(max(0, cy - h / 2), H - h)
    return [x1, y1, x1 + w, y1 + h]


def lerp(v, t, lam):
    return [lam * tt + (1 - lam) * vv for vv, tt in zip(v, t)]


def closest(bs, ref):
    c = ((ref[0] + ref[2]) / 2, (ref[1] + ref[3]) / 2)
    return min(bs, key=lambda b: math.hypot((b[0] + b[2]) / 2 - c[0], (b[1] + b[3]) / 2 - c[1]))


def search(kind, P, lam=0.5, K=0, B=1, T=0):
    """Returns {qid: dict(objs, boxes, trace)}. Nodes are stack entries (item, object index, view, box, trace)."""
    nodes = []
    seeds = localize([(i, full_view(i), o) for i, os_ in enumerate(OBJS) for o in os_], P)
    k = 0
    for i, os_ in enumerate(OBJS):
        for j, o in enumerate(os_):
            for b in seeds[k][:B]:
                nodes.append(dict(i=i, j=j, view=full_view(i), box=b, trace=[dict(view=full_view(i), box=b, px=P)]))
            k += 1
    if kind == "tiles" and T:
        tj = []
        for i, os_ in enumerate(OBJS):
            W, H = imgs[i].size
            fw, fh = R.frame_size(W, H, 512 * 512)
            tiles = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in R.snake_views(W, H, fw / fh, fw / a.tile_mag)]
            tj += [(i, j, t) for j in range(len(os_)) for t in tiles]
        py = p_yes([(i, t, OBJS[i][j]) for i, j, t in tj], a.tile_px)
        best = {}
        for (i, j, t), p in zip(tj, py):
            best.setdefault((i, j), []).append((p, t))
        top = [(i, j, t) for (i, j), lst in best.items() for p, t in sorted(lst, key=lambda x: -x[0])[:T]]
        for (i, j, t), bs in zip(top, localize([(i, t, OBJS[i][j]) for i, j, t in top], a.view_px)):
            if bs:
                nodes.append(dict(i=i, j=j, view=t, box=bs[0], trace=[dict(view=full_view(i), box=None, px=P), dict(view=t, box=bs[0], px=a.view_px)]))
    for _ in range(K):
        jobs = []
        for n in nodes:
            n["nv"] = lerp(n["view"], expand(n["i"], n["box"]), lam)
            jobs.append((n["i"], n["nv"], OBJS[n["i"]][n["j"]]))
        for n, bs in zip(nodes, localize(jobs, a.view_px)):
            n["view"] = n.pop("nv")
            if bs:
                n["box"] = closest(bs, n["box"])
            n["trace"].append(dict(view=n["view"], box=n["box"], px=a.view_px, found=bool(bs)))
    multi = {}
    for n in nodes:
        multi.setdefault((n["i"], n["j"]), []).append(n)
    if any(len(v) > 1 for v in multi.values()):
        sc = p_yes([(n["i"], expand(n["i"], n["box"]), OBJS[n["i"]][n["j"]]) for n in nodes], a.view_px)
        for n, s in zip(nodes, sc):
            n["score"] = s
    out = {}
    for i, it in enumerate(items):
        boxes, trace = [], []
        for j in range(len(OBJS[i])):
            cand = multi.get((i, j), [])
            if cand:
                n = max(cand, key=lambda n: n.get("score", 0.0))
                boxes.append(n["box"])
                trace.append(dict(obj=OBJS[i][j], steps=n["trace"], score=n.get("score"), ncand=len(cand)))
        if not boxes:   # nothing found for any object: centre half (same fallback as the one-shot run)
            W, H = imgs[i].size
            boxes = [[W * 0.25, H * 0.25, W * 0.75, H * 0.75]]
        out[it["qid"]] = dict(objs=OBJS[i], boxes=boxes, trace=trace)
    return out


def metrics(res, part=None):
    """GT centre inside a final box / inside the final zoom view (the crop the answer arms show); per GT box.
    part: None = all, 0 = dev (even question ids), 1 = held-out (odd)."""
    hb, hv, iou = [], [], []
    for i, it in enumerate(items):
        if part is not None and int(it["qid"]) % 2 != part:
            continue
        W, H = imgs[i].size
        fw, fh = R.frame_size(W, H, 512 * 512)
        bx = res[it["qid"]]["boxes"]
        views = [R.to_cam(b, W, H, fw / fh, 1.6, fw / 2.0) for b in bx]
        views = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in views]
        for g in it["gt"]:
            c = ((g[0] + g[2]) / 2, (g[1] + g[3]) / 2)
            hb.append(any(b[0] <= c[0] <= b[2] and b[1] <= c[1] <= b[3] for b in bx))
            hv.append(any(v[0] <= c[0] <= v[2] and v[1] <= c[1] <= v[3] for v in views))
            best = 0.0
            for b in bx:
                ix, iy = max(0, min(b[2], g[2]) - max(b[0], g[0])), max(0, min(b[3], g[3]) - max(b[1], g[1]))
                inter = ix * iy
                best = max(best, inter / ((b[2] - b[0]) * (b[3] - b[1]) + (g[2] - g[0]) * (g[3] - g[1]) - inter))
            iou.append(best)
    return dict(box_hit=100 * np.mean(hb), view_hit=100 * np.mean(hv), iou=float(np.mean(iou)))


t0 = time.time()
OBJS = objects()
print("objects, first 5:", OBJS[:5], flush=True)
for spec in a.strategies.split(","):
    CALLS.clear()
    TOK.clear()
    kind, rest = spec.split("@")
    parts = rest.split(":")
    P = PX[parts[0]]
    kw = dict(lam=float(parts[1]) if len(parts) > 1 else 0.5, K=int(parts[2]) if len(parts) > 2 else 0)
    if kind == "tree":
        kw["B"] = int(parts[3])
    if kind == "tiles":
        kw["B"], kw["T"] = 2, int(parts[3])
    t1 = time.time()
    res = search(kind, P, **kw)
    m = dict(all=metrics(res), dev=metrics(res, 0), held=metrics(res, 1))
    name = spec.replace("@", "_").replace(":", "_") + a.tag
    json.dump(dict(spec=spec, metrics=m, calls=dict(CALLS), tokens=dict(TOK), sec=time.time() - t1, res=res), open(f"{a.out}/boxes/{mname}/{name}.json", "w"))
    print(f"{mname} {spec:22s} view_hit dev {m['dev']['view_hit']:5.1f} held {m['held']['view_hit']:5.1f} | all: box_hit "
          f"{m['all']['box_hit']:5.1f} view_hit {m['all']['view_hit']:5.1f} iou {m['all']['iou']:.3f}  "
          f"calls/q {sum(CALLS.values()) / len(items):5.1f}  prompt tok/q {sum(TOK.values()) / len(items):6.0f}  {time.time() - t1:5.0f}s", flush=True)
print(f"total {time.time() - t0:.0f}s")
