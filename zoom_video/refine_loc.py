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

import bench  # noqa: E402
import ckpt  # noqa: E402
import render as R  # noqa: E402

RAW = "/work3/monka/TTAugV2/data/vstar_raw"
HERE = "/work3/monka/Hackt"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="vstar", help="vstar, or a benchdata/<bench> folder from prep_bench.py")
ap.add_argument("--data", default="", help="a benchmark folder in V* layout (e.g. prep_treebench.py output); overrides --bench")
ap.add_argument("--out", default=HERE, help="boxes are saved to <out>/boxes/<model>/ (plus /<bench> for --bench other than vstar)")
ap.add_argument("--chunk_q", type=int, default=64, help="questions whose images are open at once")
ap.add_argument("--strategies", default="one@1m")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--view_px", type=int, default=1024 * 1024, help="pixels of a refinement view")
ap.add_argument("--max_up", type=float, default=3.0, help="largest upsampling of a refinement view")
ap.add_argument("--margin", type=float, default=3.0, help="zoom target = box x margin (min side --min_side)")
ap.add_argument("--min_side", type=float, default=160.0)
ap.add_argument("--tile_mag", type=float, default=1.0, help="tiles = snake views of width frame_width / tile_mag (1 = native-res 640 px views)")
ap.add_argument("--tile_px", type=int, default=512 * 512, help="pixels a tile is rendered at for the yes/no check")
ap.add_argument("--tile_max", type=int, default=0, help="cap on tiles per object (tiles widen until under it); 0 = no cap")
ap.add_argument("--tag", default="", help="appended to the saved file names")
ap.add_argument("--attn", default="", help="attention seeds from attn_loc.py, used by the attn strategy")
ap.add_argument("--gpu_util", type=float, default=0.8)
ap.add_argument("--coords", default="1000", choices=["1000", "abs"], help="box coordinates: 0-1000 (Qwen3-VL, InternVL) or pixels of the image sent (Qwen2.5-VL)")
ap.add_argument("--max_model_len", type=int, default=16384)
ap.add_argument("--req_chunk", type=int, default=512, help="requests built and sent per vLLM call (bounds CPU memory; from JensPars, treebench-mem-fix)")
a = ap.parse_args()
PX = {"512": 512 * 512, "1m": 1024 * 1024, "2m": 2 * 1024 * 1024, "4m": 4 * 1024 * 1024, "16m": 16 * 1024 * 1024}
mname = a.model.split("/")[-1]
bdir = f"{a.out}/boxes/{mname}" + (f"/{a.bench}" if a.bench != "vstar" and not a.data else "")
os.makedirs(bdir, exist_ok=True)


ALL = bench.load_dir(a.data, a.n) if a.data else bench.load(a.bench, a.n)        # every question; searches run on chunks of them (items, imgs, OBJS = the current chunk)
items, imgs = ALL, []

import fam  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402
from PIL import ImageDraw, ImageFont  # noqa: E402

proc, LLM_KW, _, _ = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=a.max_model_len, limit_mm_per_prompt={"image": 1, "video": 1},
          gpu_memory_utilization=a.gpu_util, seed=0, **LLM_KW)
SP_LOC = SamplingParams(temperature=0.0, max_tokens=200)
SP_YN = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
SP_OBJ = SamplingParams(temperature=0.0, max_tokens=60)
CALLS, TOK = {}, {}


def chat(text, image=True):
    content = ([{"type": "image"}] if image else []) + [{"type": "text", "text": text}]
    return proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)


def render_view(img, v, px):
    """Crop view v = [x1, y1, x2, y2] of the original and resize to about px pixels (sides multiple of 32, upsampling <= max_up)."""
    x1, y1, x2, y2 = v
    w, h = max(1.0, x2 - x1), max(1.0, y2 - y1)
    s = min(math.sqrt(px / (w * h)), a.max_up)
    W2, H2 = max(256, round(w * s / 32) * 32), max(256, round(h * s / 32) * 32)
    return img.crop((round(x1), round(y1), round(x2), round(y2))).resize((W2, H2), Image.LANCZOS)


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
        sx, sy = (1000, 1000) if a.coords == "1000" else render_view(imgs[i], v, px).size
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
            vw_ = fw / a.tile_mag
            sv = R.snake_views(W, H, fw / fh, vw_)
            while a.tile_max and len(sv) > a.tile_max:
                vw_ *= 1.05
                sv = R.snake_views(W, H, fw / fh, vw_)
            tiles = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in sv]
            tj += [(i, j, t) for j in range(len(os_)) for t in tiles]
        py = p_yes([(i, t, OBJS[i][j]) for i, j, t in tj], a.tile_px)
        best = {}
        for (i, j, t), p in zip(tj, py):
            best.setdefault((i, j), []).append((p, t))
        top = [(i, j, t) for (i, j), lst in best.items() for p, t in sorted(lst, key=lambda x: -x[0])[:T]]
        for (i, j, t), bs in zip(top, localize([(i, t, OBJS[i][j]) for i, j, t in top], a.view_px)):
            if bs:
                nodes.append(dict(i=i, j=j, view=t, box=bs[0], trace=[dict(view=full_view(i), box=None, px=P), dict(view=t, box=bs[0], px=a.view_px)]))
    return finish(nodes, lam, K)


def ask(P, n=1):
    """One call: a first answer plus the regions needed to answer, chosen from the whole question (not from object names).
    n > 1: n sampled proposals from the same call (the photo is read once); proposal k is kept under alts[k]."""
    reqs = [dict(prompt=chat(it["text"].rsplit("\n", 1)[0] + '\nAnswer the question, and give the bounding box of every image region you need to look at to be sure '
                             '(one per object, at most 3), in JSON: {"answer": "<option letter or number>", "regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]}'),
                 multi_modal_data={"image": [render_view(imgs[i], full_view(i), P)]}) for i, it in enumerate(items)]
    out = {}
    sp = SamplingParams(temperature=0.0, max_tokens=220) if n == 1 else SamplingParams(n=n, temperature=0.8, top_p=0.95, max_tokens=220, seed=0)
    for i, it, k, t in [(i, it, k, o.text) for i, (it, r) in enumerate(zip(items, gen(reqs, sp, "ask"))) for k, o in enumerate(r.outputs)]:
        W, H = imgs[i].size
        sx, sy = (1000, 1000) if a.coords == "1000" else render_view(imgs[i], full_view(i), P).size
        bs = []
        for x1, y1, x2, y2 in quads(t):
            b = [max(0, min(x1, x2) / sx * W), max(0, min(y1, y2) / sy * H), min(W, max(x1, x2) / sx * W), min(H, max(y1, y2) / sy * H)]
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and b not in bs:
                bs.append(b)
        m = re.search(r'"answer"\s*:\s*"?\(?([A-Za-z0-9]+)', t)
        e = dict(objs=OBJS[i], boxes=bs[:3] or [[W * 0.25, H * 0.25, W * 0.75, H * 0.75]], found=bool(bs), first=m.group(1) if m else "", trace=[])
        out.setdefault(it["qid"], dict(e, alts=[]))["alts"].append(e)
    return out


def blank(im, boxes):
    """The photo with regions made unreadable (a few average colours stay), as the erase arm of vstar_zoom.py."""
    from PIL import ImageFilter
    im, (W, H) = im.copy(), im.size
    for b in boxes:
        mx, my = 0.1 * (b[2] - b[0]), 0.1 * (b[3] - b[1])
        r = [int(max(0, b[0] - mx)), int(max(0, b[1] - my)), int(min(W, b[2] + mx + 1)), int(min(H, b[3] + my + 1))]
        c = im.crop(r)
        im.paste(c.resize((2, 2), Image.BOX).resize(c.size, Image.BICUBIC).filter(ImageFilter.GaussianBlur(3)), r[:2])
    return im


def look_elsewhere(P, K):
    """Inhibition of return: K rounds of ask(); before each new round the regions already seen are erased from the photo, so the model has to
    look somewhere else. Round k is kept under alts[k]."""
    global imgs
    orig, out = imgs, {}
    seen = [[] for _ in items]
    for _ in range(K):
        imgs = [blank(im, b) for im, b in zip(orig, seen)]
        r = ask(P)
        for i, it in enumerate(items):
            e = {k: v for k, v in r[it["qid"]].items() if k != "alts"}
            out.setdefault(it["qid"], dict(e, alts=[]))["alts"].append(e)
            seen[i] += e["boxes"] if e["found"] else []
    imgs = orig
    return out


FILM = ('\nAnswer the question. Then say what should be filmed so that you can check your answer, in JSON: {"answer": "<option letter or number>", "film": "zoom" or "count", '
        '"regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]}. Use "zoom" to look closely: give the region(s) you need to see, at most 3. '
        'Use "count" only when the question asks how many: give one box for every single object that has to be counted.')


def film(P):
    """One call for every kind of question: a first answer, what to film (zoom or count) and the boxes for it."""
    reqs = [dict(prompt=chat(it["text"].rsplit("\n", 1)[0] + FILM), multi_modal_data={"image": [render_view(imgs[i], full_view(i), P)]}) for i, it in enumerate(items)]
    out = {}
    for i, (it, r) in enumerate(zip(items, gen(reqs, SamplingParams(temperature=0.0, max_tokens=4096), "film"))):
        t, (W, H) = r.outputs[0].text, imgs[i].size
        sx, sy = (1000, 1000) if a.coords == "1000" else render_view(imgs[i], full_view(i), P).size
        mode = "count" if re.search(r'"film"\s*:\s*"count"', t) else "zoom"
        bs = []
        for x1, y1, x2, y2 in quads(t):
            b = [max(0, min(x1, x2) / sx * W), max(0, min(y1, y2) / sy * H), min(W, max(x1, x2) / sx * W), min(H, max(y1, y2) / sy * H)]
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and b not in bs:
                bs.append(b)
        m = re.search(r'"answer"\s*:\s*"?\(?([A-Za-z0-9]+)', t)
        out[it["qid"]] = dict(objs=OBJS[i], boxes=(bs if mode == "count" else bs[:3]) or [[W * 0.25, H * 0.25, W * 0.75, H * 0.75]], found=bool(bs), first=m.group(1) if m else "", mode=mode, trace=[])
    return out


def seek(P, K, T, B=1):
    """Search by time: one scan video per question (every native-resolution tile held for two frames); for each object the model answers at which
    second it is visible, from the T most likely times; those tiles and the B best whole-photo boxes become stack entries, as in the tile search."""
    nodes, jobs = [], []
    seeds = localize([(i, full_view(i), o) for i, os_ in enumerate(OBJS) for o in os_], P)
    k = 0
    for i, os_ in enumerate(OBJS):
        W, H = imgs[i].size
        fw, fh = R.frame_size(W, H, a.tile_px)
        vw_ = fw / a.tile_mag
        sv = R.snake_views(W, H, fw / fh, vw_)
        while len(sv) > (a.tile_max or 40):
            vw_ *= 1.05
            sv = R.snake_views(W, H, fw / fh, vw_)
        fr = np.stack([np.asarray(R.cam_crop(imgs[i], c, (fw, fh))) for c in sv for _ in range(2)])
        n = len(fr)
        vm = {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False}
        times = [f"{(4 * t + 1) / 4:.1f}" for t in range(len(sv))]             # the timestamp text the model sees before each tile
        tiles = [[cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] for cx, cy, w, h in sv]
        for j, o in enumerate(os_):
            for b in seeds[k][:B]:
                nodes.append(dict(i=i, j=j, view=full_view(i), box=b, trace=[dict(view=full_view(i), box=b, px=P)]))
            k += 1
            pr = proc.apply_chat_template([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text":
                 f"The video scans one photo part by part. At which second is the {o} visible most clearly? Answer with the time in seconds only."}]}],
                 tokenize=False, add_generation_prompt=True)
            jobs.append(dict(i=i, j=j, tiles=tiles, left=list(times), times=times, req=dict(prompt=pr, multi_modal_data={"video": [(fr, vm)]})))
    for _ in range(T):                                    # next-best time = the same question with the earlier answers removed (prompt is cached)
        sps = [SamplingParams(temperature=0.0, max_tokens=8, structured_outputs=StructuredOutputsParams(choice=q["left"])) for q in jobs]
        CALLS["seek"] = CALLS.get("seek", 0) + len(jobs)
        outs = llm.generate([q["req"] for q in jobs], sps, use_tqdm=False)
        TOK["seek"] = TOK.get("seek", 0) + (sum(len(o.prompt_token_ids) for o in outs) if _ == 0 else 0)
        top = []
        for q, o in zip(jobs, outs):
            t = o.outputs[0].text.strip()
            if t in q["left"]:
                q["left"].remove(t)
                top.append((q["i"], q["j"], q["tiles"][q["times"].index(t)]))
        for (i, j, t), bs in zip(top, localize([(i, t, OBJS[i][j]) for i, j, t in top], a.view_px)):
            if bs:
                nodes.append(dict(i=i, j=j, view=t, box=bs[0], trace=[dict(view=full_view(i), box=None, px=P), dict(view=t, box=bs[0], px=a.view_px)]))
    return finish(nodes, 0.5, K)


def finish(nodes, lam, K):
    """Refine every stack entry K rounds, pick the best entry per (item, object) with P(yes), format the output."""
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


COLORS = [("red", (235, 45, 45)), ("green", (40, 190, 70)), ("blue", (45, 100, 240)), ("yellow", (245, 225, 40)), ("purple", (160, 70, 210)),
          ("orange", (250, 145, 30)), ("pink", (245, 120, 190)), ("cyan", (40, 215, 225)), ("white", (250, 250, 250))]


def choose(jobs, sp_tag):
    """jobs: [(PIL image, prompt text, choices)] -> chosen string per job (constrained decoding)."""
    reqs = [dict(prompt=chat(t), multi_modal_data={"image": [im]}) for im, t, ch in jobs]
    sps = [SamplingParams(temperature=0.0, max_tokens=4, structured_outputs=StructuredOutputsParams(choice=list(ch))) for _, _, ch in jobs]
    CALLS[sp_tag] = CALLS.get(sp_tag, 0) + len(reqs)
    outs = llm.generate(reqs, sps, use_tqdm=False) if reqs else []
    TOK[sp_tag] = TOK.get(sp_tag, 0) + sum(len(o.prompt_token_ids) for o in outs)
    return [o.outputs[0].text.strip() for o in outs]


def halves(v, axis, o):
    x1, y1, x2, y2 = v
    if axis == 0:
        w = (x2 - x1) * (1 + o) / 2
        return [[x1, y1, x1 + w, y2], [x2 - w, y1, x2, y2]]
    h = (y2 - y1) * (1 + o) / 2
    return [[x1, y1, x2, y1 + h], [x1, y2 - h, x2, y2]]


def grid_cells(v, g, o):
    x1, y1, x2, y2 = v
    cw, ch = (x2 - x1) / g, (y2 - y1) / g
    out = []
    for r in range(g):
        for c in range(g):
            cx, cy = x1 + (c + 0.5) * cw, y1 + (r + 0.5) * ch
            w, h = cw * (1 + o), ch * (1 + o)
            out.append([max(x1, cx - w / 2), max(y1, cy - h / 2), min(x2, cx + w / 2), min(y2, cy + h / 2)])
    return out


def draw_split(img, v, axis, px):
    """The view with a yellow dividing line through its middle and the two side names written in."""
    im = render_view(img, v, px)
    d = ImageDraw.Draw(im)
    W2, H2 = im.size
    f = ImageFont.load_default(size=max(18, W2 // 30))
    lw = max(3, W2 // 250)
    if axis == 0:
        d.line((W2 / 2, 0, W2 / 2, H2), fill=(255, 230, 0), width=lw)
        for t, x in (("left", W2 * 0.02), ("right", W2 * 0.98)):
            d.text((x, H2 * 0.03), t, fill=(255, 230, 0), font=f, anchor="la" if t == "left" else "ra", stroke_width=3, stroke_fill=(0, 0, 0))
    else:
        d.line((0, H2 / 2, W2, H2 / 2), fill=(255, 230, 0), width=lw)
        for t, y in (("top", H2 * 0.02), ("bottom", H2 * 0.98)):
            d.text((W2 * 0.02, y), t, fill=(255, 230, 0), font=f, anchor="la" if t == "top" else "ld", stroke_width=3, stroke_fill=(0, 0, 0))
    return im


def draw_cells(img, v, cells, px):
    """The view with each candidate box outlined in its colour and labelled with the colour name."""
    im = render_view(img, v, px)
    d = ImageDraw.Draw(im)
    W2, H2 = im.size
    sx, sy = W2 / (v[2] - v[0]), H2 / (v[3] - v[1])
    f = ImageFont.load_default(size=max(16, W2 // 40))
    lw = max(3, W2 // 300)
    for (name, col), c in zip(COLORS, cells):
        r = ((c[0] - v[0]) * sx, (c[1] - v[1]) * sy, (c[2] - v[0]) * sx, (c[3] - v[1]) * sy)
        d.rectangle(r, outline=col, width=lw)
        d.text((r[0] + lw + 2, r[1] + lw + 1), name, fill=col, font=f, stroke_width=3, stroke_fill=(0, 0, 0))
    return im


def hier(kind, P, o=0.25, beam=1, K=1, lam=0.5, g=3):
    """Hierarchical searches; each (item, object) keeps a frontier of views until they reach native-resolution tile size.
    bin:   two halves (overlap o) along alternating axes (left/right, then top/bottom), keep the `beam` halves with the highest P(yes)
    binvp: one call per level: a line is drawn through the view and the model answers left/right (top/bottom)
    som:   one call per level: a g x g grid of coloured boxes is drawn; the model names the colour that contains the object
    Leaves are localized (then refined K rounds); with several leaves the yes/no check picks one."""
    chains = []
    for i, os_ in enumerate(OBJS):
        W, H = imgs[i].size
        fw, fh = R.frame_size(W, H, 512 * 512)
        for j in range(len(os_)):
            chains.append(dict(i=i, j=j, stop=(fw, fh), front=[dict(view=full_view(i), path=[full_view(i)])], axis=0))
    small = lambda v, st: (v[2] - v[0]) <= st[0] * 1.05 and (v[3] - v[1]) <= st[1] * 1.05
    for depth in range(14):
        live = [c for c in chains if not all(small(f["view"], c["stop"]) for f in c["front"])]
        if not live:
            break
        if kind == "bin":
            jobs, owner = [], []
            for c in live:
                for f in c["front"]:
                    v = f["view"]
                    ax = c["axis"] if (v[2] - v[0] > c["stop"][0] * 1.05 and v[3] - v[1] > c["stop"][1] * 1.05) else (0 if v[2] - v[0] > c["stop"][0] * 1.05 else 1)
                    for h in halves(v, ax, o):
                        jobs.append((c["i"], h, OBJS[c["i"]][c["j"]]))
                        owner.append((c, f, h))
            py = p_yes(jobs, P)
            cand = {}
            for (c, f, h), p in zip(owner, py):
                cand.setdefault(id(c), (c, []))[1].append((p, dict(view=h, path=f["path"] + [h])))
            for c, lst in cand.values():
                c["front"] = [x for p, x in sorted(lst, key=lambda t: -t[0])[:beam]]
                c["axis"] = 1 - c["axis"]
        else:
            jobs, owner = [], []
            for c in live:
                f = c["front"][0]
                v = f["view"]
                obj = OBJS[c["i"]][c["j"]]
                if kind == "binvp":
                    ax = c["axis"] if (v[2] - v[0] > c["stop"][0] * 1.05 and v[3] - v[1] > c["stop"][1] * 1.05) else (0 if v[2] - v[0] > c["stop"][0] * 1.05 else 1)
                    names = ("left", "right") if ax == 0 else ("top", "bottom")
                    q = f'Is the {obj} on the {names[0]} or the {names[1]} side of the yellow line? Answer "{names[0]}" or "{names[1]}".'
                    jobs.append((draw_split(imgs[c["i"]], v, ax, P), q, names))
                    owner.append((c, f, dict(zip(names, halves(v, ax, o)))))
                else:
                    cells = grid_cells(v, g, o)
                    names = tuple(n for n, _ in COLORS[:len(cells)])
                    q = f"Which coloured box contains the {obj}? Answer with the colour name only."
                    jobs.append((draw_cells(imgs[c["i"]], v, cells, P), q, names))
                    owner.append((c, f, dict(zip(names, cells))))
            for (c, f, opts_), ans in zip(owner, choose(jobs, kind)):
                nv = opts_.get(ans, list(opts_.values())[0])
                c["front"] = [dict(view=nv, path=f["path"] + [nv])]
                c["axis"] = 1 - c["axis"]
    leaves = [(c, f) for c in chains for f in c["front"]]
    found = localize([(c["i"], f["view"], OBJS[c["i"]][c["j"]]) for c, f in leaves], a.view_px)
    nodes = []
    for (c, f), bs in zip(leaves, found):
        v = f["view"]
        if bs:
            ctr = [(v[0] + v[2]) / 2, (v[1] + v[3]) / 2] * 2
            b = closest(bs, ctr)
        else:
            w, h = (v[2] - v[0]) / 4, (v[3] - v[1]) / 4
            b = [v[0] + w, v[1] + h, v[2] - w, v[3] - h]
        tr = [dict(view=pv, box=None, px=P) for pv in f["path"]] + [dict(view=v, box=b, px=a.view_px, found=bool(bs))]
        nodes.append(dict(i=c["i"], j=c["j"], view=v, box=b, trace=tr))
    return finish(nodes, lam, K)


def attn_search(T, B, K, lam=0.5):
    """Seeds = the top-T attention peaks (native-resolution views around them) + the first B full-image boxes; each seed is
    localized, refined K rounds, and the yes/no check picks the winner. Object lists come from the attention file."""
    A = json.load(open(a.attn))["res"]
    bad = sum(A[it["qid"]]["objs"] != OBJS[i] for i, it in enumerate(items))
    print(f"attn seeds: object lists differ from this run's on {bad} questions", flush=True)
    nodes = []
    if B:
        seeds = localize([(i, full_view(i), o) for i, os_ in enumerate(OBJS) for o in os_], PX["4m"])
        k = 0
        for i, os_ in enumerate(OBJS):
            for j, o in enumerate(os_):
                for b in seeds[k][:B]:
                    nodes.append(dict(i=i, j=j, view=full_view(i), box=b, trace=[dict(view=full_view(i), box=b, px=PX["4m"])]))
                k += 1
    jobs = []
    for i, it in enumerate(items):
        for j, ob in enumerate(A[it["qid"]]["objects"][:len(OBJS[i])]):
            for sd in ob["seeds"][:T]:
                jobs.append((i, j, sd["view"]))
    for (i, j, v), bs in zip(jobs, localize([(i, v, OBJS[i][j]) for i, j, v in jobs], a.view_px)):
        if bs:
            ctr = [(v[0] + v[2]) / 2, (v[1] + v[3]) / 2] * 2
            b = closest(bs, ctr)
            nodes.append(dict(i=i, j=j, view=v, box=b, trace=[dict(view=full_view(i), box=None, px=0), dict(view=v, box=b, px=a.view_px)]))
    return finish(nodes, lam, K)


def metrics(res, part=None):
    """GT centre inside a final box / inside the final zoom view (the crop the answer arms show); per GT box.
    part: None = all, 0 = dev (even question ids), 1 = held-out (odd)."""
    hb, hv, iou = [], [], []
    for i, it in enumerate(ALL):
        if part is not None and int(re.findall(r"\d+", str(it["qid"]))[-1]) % 2 != part:
            continue
        if not it["gt"]:
            continue
        W, H = it["size"]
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
    if not hb:
        return dict(box_hit=float("nan"), view_hit=float("nan"), iou=float("nan"))
    return dict(box_hit=100 * np.mean(hb), view_hit=100 * np.mean(hv), iou=float(np.mean(iou)))


t0 = time.time()
OBJ_ALL = objects()
OBJS = OBJ_ALL
print("objects, first 5:", OBJS[:5], flush=True)
def run(kind, parts, P):
    if kind == "attn":   # attn@<T top peaks>:<B full-image seeds at 4 MP>:<refine rounds>   (needs --attn)
        return attn_search(T=int(parts[0]), B=int(parts[1]), K=int(parts[2]))
    if kind == "ior":    # ior@<px>:<rounds>: ask, erase what was seen, ask again
        return look_elsewhere(P, int(parts[1]))
    if kind == "film":   # film@<px>: first answer, zoom or count, and the boxes, in one call
        return film(P)
    if kind == "ask":    # ask@<px>[:<proposals>]: first answer + regions in one call
        return ask(P, int(parts[1]) if len(parts) > 1 else 1)
    if kind == "seek":   # seek@<px of the whole-photo boxes>:<refine rounds>:<times asked>[:<whole-photo boxes>]
        return seek(P, K=int(parts[1]), T=int(parts[2]), B=int(parts[3]) if len(parts) > 3 else 1)
    if kind in ("bin", "binvp", "som"):   # <kind>@<px>:<overlap>:<refine rounds>[:<beam>]   (refinement uses lam 0.5)
        return hier(kind, P, o=float(parts[1]), K=int(parts[2]), beam=int(parts[3]) if len(parts) > 3 else 1)
    kw = dict(lam=float(parts[1]) if len(parts) > 1 else 0.5, K=int(parts[2]) if len(parts) > 2 else 0)
    if kind == "tree":
        kw["B"] = int(parts[3])
    if kind == "tiles":
        kw["B"], kw["T"] = 2, int(parts[3])
    return search(kind, P, **kw)


for spec in a.strategies.split(","):
    CALLS.clear()
    TOK.clear()
    kind, rest = spec.split("@")
    parts = rest.split(":")
    P = PX.get(parts[0], 0)
    t1 = time.time()
    name = spec.replace("@", "_").replace(":", "_") + a.tag
    CK = ckpt.Ckpt(f"{bdir}/{name}", dict(spec=spec, **{k: v for k, v in vars(a).items() if k not in ("gpu_util", "strategies", "req_chunk", "max_model_len") and (k, v) != ("coords", "1000")}))
    res = {k: v for r in CK.rows for k, v in r.items()}
    CALLS.update(CK.extra.get("calls", {}))
    TOK.update(CK.extra.get("tok", {}))
    for c0 in range(0, len(ALL), a.chunk_q):           # only this chunk's images are open
        if c0 in CK.done:
            continue
        items, OBJS = ALL[c0:c0 + a.chunk_q], OBJ_ALL[c0:c0 + a.chunk_q]
        imgs = [Image.open(it["path"]).convert("RGB") for it in items]
        part = run(kind, parts, P)
        res.update(part)
        CK.add([part], [c0], dict(calls=dict(CALLS), tok=dict(TOK)))
        if len(ALL) > a.chunk_q:
            print(f"  [{time.time() - t1:.0f}s] {spec}: {min(len(ALL), c0 + a.chunk_q)}/{len(ALL)} questions", flush=True)
    items, OBJS, imgs = ALL, OBJ_ALL, []
    m = dict(all=metrics(res), dev=metrics(res, 0), held=metrics(res, 1))
    json.dump(dict(spec=spec, metrics=m, calls=dict(CALLS), tokens=dict(TOK), sec=time.time() - t1, res=res), open(f"{bdir}/{name}.json", "w"))
    CK.finish()
    print(f"{mname} {a.bench} {spec:22s} view_hit dev {m['dev']['view_hit']:5.1f} held {m['held']['view_hit']:5.1f} | all: box_hit "
          f"{m['all']['box_hit']:5.1f} view_hit {m['all']['view_hit']:5.1f} iou {m['all']['iou']:.3f}  "
          f"calls/q {sum(CALLS.values()) / len(ALL):5.1f}  prompt tok/q {sum(TOK.values()) / len(ALL):6.0f}  {time.time() - t1:5.0f}s", flush=True)
print(f"total {time.time() - t0:.0f}s")
