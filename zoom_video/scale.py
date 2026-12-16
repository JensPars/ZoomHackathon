"""Where should visual test-time compute go? One question, many ways to spend tokens (after Snell et al., arXiv 2408.03314, but for looking).
Axes
  photo@P          the plain photo at P megapixels                                    = more pixels
  film p,r,f,x     point on the photo at p MP; r extra rounds of pointing inside the close-up (refinement); film of f frames at x MP each
Grid: f x x at p=4, r=0; p x r at f=8, x=0.25; cheap corner p <= 1, f <= 8, x <= 0.25 (so small budgets can be split freely). Number of films and reasoning: multi.py. Model size: --model.
Every row has the tokens it cost (pointing included), so budgets can be compared. usage: python scale.py --bench vstar --model Qwen/Qwen3-VL-8B-Instruct"""
import argparse
import json
import math
import os
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import fam  # noqa: E402
import render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--photo", default="0.25,1,2,4,8,16")
ap.add_argument("--point", default="0.5,1,2,4")
ap.add_argument("--rounds", type=int, default=2)
ap.add_argument("--frames", default="2,4,8,16")
ap.add_argument("--px", default="0.0625,0.25,1")
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--suffix", default="")
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
F = lambda s: [float(x) for x in s.split(",")]  # noqa: E731
MP = 1024 * 1024

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, KW, HOLD, _ = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=20480, limit_mm_per_prompt={"image": 1, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=24, seed=0, **KW)
chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)  # noqa: E731
DESC = "The video was made from one still photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
ASK = ('\nAnswer the question, and give the bounding box of every image region you need to look at to be sure (one per object, at most 3), in JSON: '
       '{"answer": "<option letter or number>", "regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]}')
LOC = '\nThis picture is one part of a larger photo. Do not answer. Give the bounding box of the region in this picture that is needed to answer the question, in JSON: [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]'
QUAD = re.compile(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)")
size = lambda im, mp: R.resized(im, R.frame_size(*im.size, mp * MP))  # noqa: E731


def boxes(t, v):
    """0-1000 boxes of a reply about view v -> boxes in photo pixels."""
    out = []
    for q in QUAD.findall(t):
        x1, y1, x2, y2 = map(float, q)
        w, h = v[2] - v[0], v[3] - v[1]
        b = [v[0] + min(x1, x2) / 1000 * w, v[1] + min(y1, y2) / 1000 * h, v[0] + max(x1, x2) / 1000 * w, v[1] + max(y1, y2) / 1000 * h]
        b = [max(v[0], b[0]), max(v[1], b[1]), min(v[2], b[2]), min(v[3], b[3])]
        if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and b not in out:
            out.append(b)
    return out


def around(b, W, H, k=3.0):
    """The part of the photo that a refinement round looks at: the box with k times its size, at least 320 pixels wide and high."""
    w, h = max(320, (b[2] - b[0]) * k), max(320, (b[3] - b[1]) * k)
    cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    x1, y1 = min(max(0, cx - w / 2), max(0, W - w)), min(max(0, cy - h / 2), max(0, H - h))
    return [x1, y1, min(W, x1 + w), min(H, y1 + h)]


def film(im, bs, f, x):
    fr = R.render_cached(im, R.zoom_script(bs), x * MP, int(f), max_up=4.0)
    fr = fr if HOLD == 2 else fr[::2]
    n = len(fr)
    return (np.stack([np.asarray(p) for p in fr]), {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False})


items = bench.load(a.bench, a.n)
tag = a.model.split("/")[-1] + f"_scale_{a.bench}" + (f"_n{a.n}" if a.n else "") + a.suffix
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk")})
for c0 in range(0, len(items), a.chunk):
    chunk = [it for it in items[c0:c0 + a.chunk] if it["qid"] not in CK.done]
    if not chunk:
        continue
    ims = {it["qid"]: R.photo(it["path"]) for it in chunk}
    spent, bx = {}, {}                                    # (question, p, r) -> tokens so far / boxes
    # pointing at every photo size, then refinement rounds inside the close-up
    J = [(it, p) for it in chunk for p in F(a.point)]
    o = llm.generate([dict(prompt=chat([{"type": "image"}, {"type": "text", "text": it["text"].rsplit("\n", 1)[0] + ASK}]), multi_modal_data={"image": [size(ims[it["qid"]], p)]}) for it, p in J],
                     SamplingParams(temperature=0.0, max_tokens=220), use_tqdm=False)
    for (it, p), r in zip(J, o):
        W, H = ims[it["qid"]].size
        bx[(it["qid"], p, 0)] = boxes(r.outputs[0].text, [0, 0, W, H])[:2] or [[W * .25, H * .25, W * .75, H * .75]]
        spent[(it["qid"], p, 0)] = len(r.prompt_token_ids) + len(r.outputs[0].token_ids)
    for r_ in range(1, a.rounds + 1):
        J = [(it, p, i, around(b, *ims[it["qid"]].size)) for it in chunk for p in F(a.point) for i, b in enumerate(bx[(it["qid"], p, r_ - 1)])]
        o = llm.generate([dict(prompt=chat([{"type": "image"}, {"type": "text", "text": it["text"].rsplit("\n", 1)[0] + LOC}]),
                               multi_modal_data={"image": [size(ims[it["qid"]].crop([round(z) for z in v]), 0.5)]}) for it, p, i, v in J], SamplingParams(temperature=0.0, max_tokens=120), use_tqdm=False)
        for (it, p, i, v), r in zip(J, o):
            k, k0 = (it["qid"], p, r_), (it["qid"], p, r_ - 1)
            new = boxes(r.outputs[0].text, v)
            bx.setdefault(k, []).append(new[0] if new else bx[k0][i])
            spent[k] = spent.get(k, spent[k0]) + len(r.prompt_token_ids) + len(r.outputs[0].token_ids)
    # answers
    J = []
    for it in chunk:
        im, q = ims[it["qid"]], it["qid"]
        L = list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))
        for P in F(a.photo):
            J.append((it, f"photo@{P:g}", L, 0, dict(prompt=chat([{"type": "image"}, {"type": "text", "text": it["text"]}]), multi_modal_data={"image": [size(im, P)]})))
        cf = {(4.0, 0, f, x) for f in F(a.frames) for x in F(a.px)} | {(p, r_, 8.0, 0.25) for p in F(a.point) for r_ in range(a.rounds + 1)} | {(p, 0, f, x) for p in F(a.point) if p <= 1 for f in F(a.frames) if f <= 8 for x in F(a.px) if x <= 0.25} | {(p, 0, 8.0, x) for p in F(a.point) if p > 4 for x in F(a.px)}
        for p, r_, f, x in sorted(cf):
            J.append((it, f"film {p:g},{r_},{f:g},{x:g}", L, spent[(q, p, r_)], dict(prompt=chat([{"type": "video"}, {"type": "text", "text": DESC + it["text"]}]), multi_modal_data={"video": [film(im, bx[(q, p, r_)], f, x)]})))
    o = llm.generate([j[4] for j in J], [SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=j[2])) for j in J], use_tqdm=False)
    rows = []
    for (it, arm, L, s0, _), r in zip(J, o):
        d = {}
        for v in r.outputs[0].logprobs[0].values():
            t = (v.decoded_token or "").strip()
            d[t] = d.get(t, 0) + math.exp(v.logprob)
        d = {x: round(d.get(x, 0), 6) for x in L}
        p = max(d, key=d.get)
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="scale", arm=arm, pred=p, correct=int(p == it["label"]), conf=d[p], dist=d, tokens=s0 + len(r.prompt_token_ids) + 1))
    CK.add(rows, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
print("done")
