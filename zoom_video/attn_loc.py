"""Attention-based localization (WILMA / ViCrop style, training-free) with a frozen Qwen3-VL in Hugging Face transformers.
For each object: attention of the last prompt token to the image tokens, per layer and head, for "Locate the <object> in the image."
and for three generic negative prompts. Heads are ranked by gamma = attention mass on the image x (1 - cosine(positive, negative));
the top-k heads' log ratios log(S / B) are averaged into one map F. Saved per object: the map, its peak, and seed views
(boxes around the top peaks) that refine_loc.py can localize and verify.
usage: CUDA_VISIBLE_DEVICES=1 python attn_loc.py --model Qwen/Qwen3-VL-8B-Instruct --objs_from boxes/Qwen3-VL-8B-Instruct/one_1m.json
"""
import argparse
import json
import math
import os
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import render as R  # noqa: E402

RAW = "/work3/monka/TTAugV2/data/vstar_raw"
HERE = "/work3/monka/Hackt"
ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--objs_from", required=True, help="boxes JSON from refine_loc.py (same model): its object lists are reused")
ap.add_argument("--px", type=int, default=1024 * 1024)
ap.add_argument("--topk", type=int, default=16)
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--tag", default="")
a = ap.parse_args()
NEG = ["a nondescript area", "the space between objects", "everything except the subject"]
mname = a.model.split("/")[-1]
os.makedirs(f"{HERE}/attn", exist_ok=True)

from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, attn_implementation="eager").cuda().eval()
IMG_TOK = model.config.image_token_id


def fit(img, px):
    return img.resize(R.frame_size(*img.size, min(px, img.size[0] * img.size[1])), Image.LANCZOS)


@torch.no_grad()
def att_maps(img, text):
    """[layers, heads, gh, gw] attention of the last prompt token over the image tokens."""
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    prompt = proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    inp = proc(text=[prompt], images=[img], return_tensors="pt").to("cuda")
    out = model(**inp, output_attentions=True, use_cache=False)
    ids = inp["input_ids"][0]
    pos = (ids == IMG_TOK).nonzero().flatten()
    t, gh, gw = inp["image_grid_thw"][0].tolist()
    gh, gw = gh // 2, gw // 2                     # spatial merge 2x2
    A = torch.stack([L[0, :, -1, pos] for L in out.attentions]).float()   # [layers, heads, n_image_tokens]
    return A.reshape(A.shape[0], A.shape[1], gh, gw).cpu().numpy()


def combine(S, B, k):
    """WILMA-style head selection and log-ratio map."""
    Ls, Hs = S.shape[:2]
    s, b = S.reshape(Ls * Hs, -1), B.reshape(Ls * Hs, -1)
    mass = s.sum(1)
    sn, bn = s / (s.sum(1, keepdims=True) + 1e-12), b / (b.sum(1, keepdims=True) + 1e-12)
    cos = (sn * bn).sum(1) / (np.linalg.norm(sn, axis=1) * np.linalg.norm(bn, axis=1) + 1e-12)
    gamma = mass * (1 - cos)
    top = np.argsort(-gamma)[:k]
    F = np.log((sn[top] + 1e-6) / (bn[top] + 1e-6)).mean(0)
    return F.reshape(S.shape[2:]), top.tolist()


def peaks(F, n=3, sup=2):
    """Top-n local maxima of a lightly smoothed map, with non-maximum suppression in a (2 sup + 1) cell window."""
    from scipy.ndimage import uniform_filter
    G = uniform_filter(F, size=3, mode="nearest")
    out, G2 = [], G.copy()
    for _ in range(n):
        r, c = np.unravel_index(np.argmax(G2), G2.shape)
        out.append((int(r), int(c), float(G2[r, c])))
        G2[max(0, r - sup):r + sup + 1, max(0, c - sup):c + sup + 1] = -np.inf
    return out


src = json.load(open(a.objs_from))["res"]
items = [json.loads(l) for l in open(f"{RAW}/test_questions.jsonl")]
items = items[:a.n] if a.n else items
res, t0 = {}, time.time()
for k, d in enumerate(items):
    q = d["question_id"]
    im = Image.open(f"{RAW}/{d['image']}").convert("RGB")
    W, H = im.size
    view = fit(im, a.px)
    B = np.mean([att_maps(view, f"Locate {n} in the image.") for n in NEG], axis=0)
    objs = src[q]["objs"]
    out = []
    for o in objs:
        S = att_maps(view, f"Locate the {o} in the image.")
        F, heads = combine(S, B, a.topk)
        gh, gw = F.shape
        pk = peaks(F)
        fw, fh = R.frame_size(W, H, 512 * 512)
        seeds = []
        for r, c, v in pk:                        # a native-resolution tile view centred on each peak
            cx, cy = (c + 0.5) / gw * W, (r + 0.5) / gh * H
            x1, y1 = min(max(0, cx - fw / 2), W - fw), min(max(0, cy - fh / 2), H - fh)
            seeds.append(dict(view=[x1, y1, x1 + fw, y1 + fh], peak=[cx, cy], score=v))
        out.append(dict(obj=o, seeds=seeds, map=np.round(F, 3).tolist(), heads=heads))
    res[q] = dict(objs=objs, size=[W, H], grid=list(F.shape), objects=out)
    if k % 20 == 0:
        print(f"[{time.time() - t0:.0f}s] {k + 1}/{len(items)}", flush=True)

# localization quality of the peaks alone: GT centre inside the first / any of the 3 seed views
hit1, hit3 = [], []
for d in items:
    ann = json.load(open(f"{RAW}/{d['image'].replace('.jpg', '.json')}"))
    r = res[d["question_id"]]
    for x, y, w, h in ann["bbox"]:
        c = (x + w / 2, y + h / 2)
        inside = lambda v: v[0] <= c[0] <= v[2] and v[1] <= c[1] <= v[3]
        hit1.append(any(inside(o["seeds"][0]["view"]) for o in r["objects"]))
        hit3.append(any(inside(s["view"]) for o in r["objects"] for s in o["seeds"]))
print(f"{mname} attention px={a.px} topk={a.topk}: GT centre in top-1 seed view {100 * np.mean(hit1):.1f}%, in any of top-3 {100 * np.mean(hit3):.1f}%  ({time.time() - t0:.0f}s)")
json.dump(dict(px=a.px, topk=a.topk, neg=NEG, hit1=100 * np.mean(hit1), hit3=100 * np.mean(hit3), res=res),
          open(f"{HERE}/attn/{mname}_px{a.px}_k{a.topk}{a.tag}.json", "w"))
