"""Reasoning with visual primitives: the model sketches on the photo, then answers from a video of its sketch.

Call 1 (plan): photo + question -> JSON {"shapes": [{"type": box | circle | point | line | arrow, x1, y1, x2, y2, label}, ...]},
in drawing order, at most --shapes (it may give none). Code draws the shapes on the photo one by one.
Call 2 (answer), one per arm, each a readout of the probability of every option letter:
  base        photo alone
  json        photo + the shapes as JSON text                      (the plan without any drawing)
  video       photo + video: clean photo, then one shape added per step (each step held --hold frames)
  frames      photo + the same steps as separate images            (same pixels and tokens as video, image pathway)
  final       photo + one image with all shapes drawn              (does drawing them one by one matter)
  video+json  photo + video + the JSON text
Questions where the model drew nothing answer every arm from the photo alone.
usage: CUDA_VISIBLE_DEVICES=0 python sketch.py --model Qwen/Qwen3-VL-8B-Instruct --data <bench in V* layout> --out <dir>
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
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--data", required=True, help="benchmark folder in V* layout (prep_treebench.py output, or V* itself)")
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=0, help="first n questions (0 = all)")
ap.add_argument("--shapes", type=int, default=6, help="shapes the model may draw, at most")
ap.add_argument("--arms", default="base,json,video,frames,final,video+json")
ap.add_argument("--photo_px", type=int, default=4 * 1024 * 1024, help="the photo is resized (also enlarged) to this many pixels, for every call")
ap.add_argument("--frame_px", type=int, default=1024 * 1024, help="pixels of a drawing frame")
ap.add_argument("--hold", type=int, default=2, help="video frames per drawing step (2 = one token group of its own)")
ap.add_argument("--dump", type=int, default=16, help="save the finished sketch of the first k questions to <out>/sketches/")
ap.add_argument("--chunk", type=int, default=24)
ap.add_argument("--req_chunk", type=int, default=24, help="requests built and sent per vLLM call (bounds CPU memory)")
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--suffix", default="")
a = ap.parse_args()
ARMS = a.arms.split(",")
os.makedirs(f"{a.out}/sketches", exist_ok=True)
tag = f"{a.model.rstrip('/').split('/')[-1]}_{os.path.basename(a.data.rstrip('/'))}" + (f"_n{a.n}" if a.n else "") + a.suffix
TYPES = ["box", "circle", "point", "line", "arrow"]
SCHEMA = {"type": "object", "required": ["shapes"], "properties": {"shapes": {"type": "array", "items": {
    "type": "object", "required": ["type", "x1", "y1", "x2", "y2", "label"],
    "properties": {"type": {"type": "string", "enum": TYPES}, "x1": {"type": "integer"}, "y1": {"type": "integer"},
                   "x2": {"type": "integer"}, "y2": {"type": "integer"}, "label": {"type": "string"}}}}}}
COLORS = [(255, 59, 48), (0, 122, 255), (52, 199, 89), (255, 149, 0), (175, 82, 222), (0, 199, 190), (255, 214, 10), (255, 45, 85)]
SKETCH = "a sketch you made on the photo to work the question out"
DESC = {
    "base": "",
    "json": f"The image is the full photo. Below it is {SKETCH}, as a list of marks in drawing order "
            "(box and circle: corners of the region; point: x1, y1; line and arrow: from x1, y1 to x2, y2, the arrow head at x2, y2; {unit}).\nSketch: {js}\n",
    "video": f"The image is the full photo. The video shows the same photo while marks are drawn on it one by one: {SKETCH}.\n",
    "frames": f"The first image is the full photo. The next images show the same photo while marks are drawn on it one by one: {SKETCH}.\n",
    "final": f"The first image is the full photo. The second image is the same photo with marks drawn on it: {SKETCH}.\n",
    "video+json": f"The image is the full photo. The video shows the same photo while marks are drawn on it one by one: {SKETCH}. "
                  "The same marks as a list ({unit}): {js}\n",
}


def load():
    out = []
    for line in open(f"{a.data}/test_questions.jsonl"):
        d = json.loads(line)
        out.append(dict(qid=d["question_id"], path=f"{a.data}/{d['image']}", text=d["text"], label=d["label"], cat=d["category"],
                        letters=d.get("letters") or re.findall(r"^\(([A-K])\)", d["text"], re.M)))
    return out[:a.n] if a.n else out


# ---------------------------------------------------------------- drawing
def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:   # Pillow < 10.1: fixed-size bitmap font
        return ImageFont.load_default()


def draw_shape(im, s, i):
    """Draw shape s (coordinates 0-1 of the frame) number i on im, in place."""
    d = ImageDraw.Draw(im)
    W, H = im.size
    c, lw = COLORS[i % len(COLORS)], max(3, round(min(W, H) / 220))
    x1, y1, x2, y2 = s["x1"] * W, s["y1"] * H, s["x2"] * W, s["y2"] * H
    lo, hi = (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))
    t = s["type"]
    if t == "box":
        d.rectangle([lo, hi], outline=c, width=lw)
        anchor = lo
    elif t == "circle":
        d.ellipse([lo, hi], outline=c, width=lw)
        anchor = lo
    elif t == "point":
        r = lw * 3
        d.ellipse([x1 - r, y1 - r, x1 + r, y1 + r], fill=c, outline=(255, 255, 255), width=max(1, lw // 2))
        anchor = (x1 + r, y1 - r)
    else:
        d.line([(x1, y1), (x2, y2)], fill=c, width=lw)
        if t == "arrow":
            ang, L = math.atan2(y2 - y1, x2 - x1), lw * 6
            d.polygon([(x2, y2)] + [(x2 - L * math.cos(ang + k), y2 - L * math.sin(ang + k)) for k in (-0.45, 0.45)], fill=c)
        anchor = (x1, y1)
    txt, f = f"{i + 1} {s['label']}".strip()[:40], font(max(14, round(min(W, H) / 38)))
    tb = d.textbbox((0, 0), txt, font=f)
    tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 8
    tx, ty = min(max(0, anchor[0]), W - tw), anchor[1] - th if anchor[1] - th >= 0 else anchor[1]
    d.rectangle([tx, ty, tx + tw, ty + th], fill=c)
    d.text((tx + 4 - tb[0], ty + 4 - tb[1]), txt, fill=(255, 255, 255) if sum(c) < 520 else (0, 0, 0), font=f)


def stages(im, shapes):
    """[clean frame, frame with shape 1, with shapes 1-2, ...] at about frame_px pixels."""
    fr = im.resize(R.frame_size(*im.size, a.frame_px), Image.LANCZOS)
    out = [fr]
    for i, s in enumerate(shapes):
        fr = fr.copy()
        draw_shape(fr, s, i)
        out.append(fr)
    return out


# ---------------------------------------------------------------- model
from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
ABS_COORDS = any(k in a.model for k in ("Qwen2.5-VL", "Qwen2-VL"))   # these ground in resized-image pixels, not 0-1000
if ABS_COORDS:
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize  # noqa: E402
    IP = proc.image_processor
    IP_MIN = getattr(IP, "min_pixels", None) or IP.size["shortest_edge"]
    IP_MAX = getattr(IP, "max_pixels", None) or IP.size["longest_edge"]
UNIT = "coordinates in pixels of the image" if ABS_COORDS else "coordinates 0-1000 on each axis of the image"
llm = LLM(model=a.model, max_model_len=20480, limit_mm_per_prompt={"image": a.shapes + 2, "video": 1}, gpu_memory_utilization=a.gpu_util, seed=0)
SP_READ = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20)
SP_PLAN = SamplingParams(temperature=0.0, max_tokens=30 + 60 * a.shapes, structured_outputs=StructuredOutputsParams(json=SCHEMA))
CALLS, TOK = {}, {}
PLAN = ("{q}\n\nDo not answer yet. First make a sketch on the photo that helps to work the answer out: mark the objects the question is about and "
        "whatever makes the relation between them visible, for example an arrow for the direction something faces or moves, a line between two "
        "objects to compare their positions or distances, boxes around the objects that must be compared or put in order. If a sketch would not "
        "help, give no shapes.\nGive the marks in the order they should be drawn, at most {m}, as JSON: "
        '{{"shapes":[{{"type":"box|circle|point|line|arrow","x1":0,"y1":0,"x2":0,"y2":0,"label":"short name"}}]}}\n'
        "box and circle: corners of the region. point: x1, y1 (x2, y2 = 0). line and arrow: from x1, y1 to x2, y2, the arrow head at x2, y2. {unit}.")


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
        reqs = [make(j) for j in jobs[c:c + a.req_chunk]]
        outs = llm.generate(reqs, sp, use_tqdm=False)
        CALLS[key] = CALLS.get(key, 0) + len(reqs)
        TOK[key] = TOK.get(key, 0) + sum(len(o.prompt_token_ids) for o in outs)
        yield from outs


def letter_probs(o, letters):
    """P(letter) from the first token's top-20 logprobs, renormalised over the options (uniform if none is in the top 20)."""
    p = dict.fromkeys(letters, 0.0)
    for lp in (o.outputs[0].logprobs or [{}])[0].values():
        t = (lp.decoded_token or "").strip(' "(')
        if t in p:
            p[t] += math.exp(lp.logprob)
    s = sum(p.values())
    return {k: (round(v / s, 4) if s > 0 else 1 / len(p)) for k, v in p.items()}


def parse(text, photo):
    """The plan's shapes: raw (the model's own coordinates, for the JSON arm) and norm (0-1 of the photo, for drawing)."""
    try:
        raw = json.loads(text)["shapes"]
    except Exception:   # cut off by max_tokens: keep the complete shape objects
        raw = []
        for m in re.findall(r"\{[^{}]*\}", text):
            try:
                raw.append(json.loads(m))
            except Exception:
                pass
    sx, sy = box_scale(photo)
    keep, norm = [], []
    for s in raw:
        try:
            t = s["type"] if s["type"] in TYPES else "box"
            v = [float(s[k]) for k in ("x1", "y1", "x2", "y2")]
        except Exception:
            continue
        n = dict(type=t, label=str(s.get("label", ""))[:40], x1=v[0] / sx, y1=v[1] / sy, x2=v[2] / sx, y2=v[3] / sy)
        if t == "point":
            n["x2"], n["y2"] = n["x1"], n["y1"]
        if not all(-0.05 <= n[k] <= 1.05 for k in ("x1", "y1", "x2", "y2")):
            continue
        if t != "point" and abs(n["x2"] - n["x1"]) + abs(n["y2"] - n["y1"]) < 0.004:
            continue   # degenerate: nothing to see
        keep.append(dict(type=t, x1=round(v[0]), y1=round(v[1]), x2=round(v[2]), y2=round(v[3]), label=n["label"]))
        norm.append(n)
    return keep[:a.shapes], norm[:a.shapes]


def answer_req(arm, it, photo, st, raw):
    """st: drawing stages (clean frame first); raw: the shapes in the model's coordinates."""
    if arm == "base" or len(st) < 2:
        return dict(prompt=prompt(["image"], it["text"]), multi_modal_data={"image": [photo]})
    t = DESC[arm].replace("{unit}", UNIT).replace("{js}", json.dumps(raw, separators=(",", ":"))) + it["text"]
    if arm == "json":
        return dict(prompt=prompt(["image"], t), multi_modal_data={"image": [photo]})
    if arm == "frames":
        return dict(prompt=prompt(["image"] * (1 + len(st)), t), multi_modal_data={"image": [photo] + st})
    if arm == "final":
        return dict(prompt=prompt(["image", "image"], t), multi_modal_data={"image": [photo, st[-1]]})
    fr = [np.asarray(f) for f in st for _ in range(a.hold)]
    fr += fr[-1:] * (len(fr) % 2)
    vm = {"fps": 2.0, "duration": len(fr) / 2.0, "total_num_frames": len(fr), "frames_indices": list(range(len(fr))),
          "video_backend": "opencv", "do_sample_frames": False}
    return dict(prompt=prompt(["image", "video"], t), multi_modal_data={"image": [photo], "video": [(np.stack(fr), vm)]})


items = load()
rows, t0 = [], time.time()
for c0 in range(0, len(items), a.chunk):
    chunk = items[c0:c0 + a.chunk]
    ims = [Image.open(it["path"]).convert("RGB") for it in chunk]
    ph = [im.resize(R.frame_size(*im.size, a.photo_px), Image.LANCZOS) for im in ims]
    idx = list(range(len(chunk)))
    plan = list(gen(idx, lambda i: dict(prompt=prompt(["image"], PLAN.format(q=chunk[i]["text"].split("\nAnswer with")[0], m=a.shapes, unit=UNIT[0].upper() + UNIT[1:])),
                                        multi_modal_data={"image": [ph[i]]}), SP_PLAN, "plan"))
    parsed = [parse(o.outputs[0].text, ph[i]) for i, o in zip(idx, plan)]
    st = [stages(ims[i], parsed[i][1]) for i in idx]
    for i, it in enumerate(chunk):
        if c0 + i < a.dump and len(st[i]) > 1:
            st[i][-1].save(f"{a.out}/sketches/{tag}_q{it['qid']}.jpg", quality=88)
    res = {}
    for arm in ARMS:
        todo = idx if arm == "base" else [i for i in idx if len(st[i]) > 1]     # nothing drawn: every arm is the base answer
        for i, o in zip(todo, gen(todo, lambda i: answer_req(arm, chunk[i], ph[i], st[i], parsed[i][0]), SP_READ, arm)):
            res[(arm, i)] = (letter_probs(o, chunk[i]["letters"]), len(o.prompt_token_ids))
    for i, it in enumerate(chunk):
        r = dict(qid=it["qid"], cat=it["cat"], label=it["label"], shapes=parsed[i][0], nshapes=len(parsed[i][0]), plan=plan[i].outputs[0].text[:1500],
                 probs={}, pred={}, correct={}, ptok={})
        for arm in ARMS:
            p, tk = res.get((arm, i)) or res[("base", i)]
            r["probs"][arm], r["pred"][arm], r["ptok"][arm] = p, max(p, key=p.get), tk
            r["correct"][arm] = int(r["pred"][arm] == it["label"])
        rows.append(r)
    print(f"[{time.time() - t0:.0f}s] {c0 + len(chunk)}/{len(items)} questions  calls {dict(CALLS)}", flush=True)

with open(f"{a.out}/{tag}_sketch.jsonl", "w") as f:
    for r in rows:
        f.write(json.dumps(r) + "\n")
with open(f"{a.out}/{tag}_sketch_rows.jsonl", "w") as f:   # vstar_zoom.py row format, for score_treebench.py
    for arm in ARMS:
        for r in rows:
            f.write(json.dumps(dict(arm=arm, src="none", qid=r["qid"], cat=r["cat"], label=r["label"], pred=r["pred"][arm],
                                    correct=r["correct"][arm], ptok=r["ptok"][arm])) + "\n")


def mcnemar(x, y):  # exact two-sided p on discordant pairs
    b = sum(1 for i, j in zip(x, y) if i and not j)
    c = sum(1 for i, j in zip(x, y) if j and not i)
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


nq = len(rows)
drawn = [r for r in rows if r["nshapes"]]
acc = lambda arm, rs: 100 * np.mean([r["correct"][arm] for r in rs]) if rs else float("nan")  # noqa: E731
ref = "video" if "video" in ARMS else ARMS[-1]
lines = [f"# {a.model}  {os.path.basename(a.data.rstrip('/'))} n={nq}  shapes<={a.shapes} photo_px={a.photo_px} frame_px={a.frame_px} hold={a.hold}",
         f"{'arm':11s} {'acc':>6s} {'d_base':>6s} {'p':>6s} {'d_' + ref:>8s} {'p':>6s} {'drawn':>6s} {'ptok':>6s}   (drawn: accuracy on the {len(drawn)} questions with a sketch)"]
for arm in ARMS:
    x, xb, xr = ([r["correct"][k] for r in rows] for k in (arm, "base", ref))
    lines.append(f"{arm:11s} {acc(arm, rows):6.1f} {acc(arm, rows) - acc('base', rows):+6.1f} {mcnemar(x, xb):6.3f} "
                 f"{acc(arm, rows) - acc(ref, rows):+8.1f} {mcnemar(x, xr):6.3f} {acc(arm, drawn):6.1f} {np.mean([r['ptok'][arm] for r in rows]):6.0f}")
ns = [r["nshapes"] for r in rows]
kinds = {}
for r in rows:
    for s in r["shapes"]:
        kinds[s["type"]] = kinds.get(s["type"], 0) + 1
lines.append(f"shapes per question: mean {np.mean(ns):.2f}, " + " ".join(f"{k}:{ns.count(k)}" for k in sorted(set(ns))) + "; types: "
             + " ".join(f"{k} {v}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])))
for cat in sorted({r["cat"] for r in rows}):
    rs = [r for r in rows if r["cat"] == cat]
    lines.append(f"  {cat:34s} n={len(rs):3d}  " + "  ".join(f"{arm} {acc(arm, rs):5.1f}" for arm in ARMS))
lines.append("calls per question: " + "  ".join(f"{k} {v / nq:.2f}" for k, v in CALLS.items()))
lines.append(f"wall time {time.time() - t0:.0f}s")
open(f"{a.out}/{tag}_sketch_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
