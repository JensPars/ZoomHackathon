"""Every instance to count, from the whole photo and from overlapping tiles (2 x 2 and 3 x 3). Raw boxes per view are saved, so merge rules can
be compared offline (merge_count.py). usage: python detect_count.py --model Qwen/Qwen3-VL-8B-Instruct --bench countqa"""
import argparse
import json
import os
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="countqa")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--grids", default="1,2,3")
ap.add_argument("--overlap", type=float, default=0.2)
ap.add_argument("--chunk", type=int, default=24)
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--max_tokens", type=int, default=4096)
a = ap.parse_args()

from transformers import AutoProcessor  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402

proc = AutoProcessor.from_pretrained(a.model)
llm = LLM(model=a.model, max_model_len=12288, limit_mm_per_prompt={"image": 1, "video": 0}, gpu_memory_utilization=a.gpu_util, max_num_seqs=32, seed=0)
INST = ("{q}\n\nDo not answer the question. Locate every object instance that has to be counted to answer it. "
        "Output one bounding box per instance in JSON: [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}}]")
PART = ("{q}\n\nThis image is one part of a larger photo. Do not answer the question. Locate every object instance in this part that has to be counted to answer it, "
        "also those cut by the edge. If there is none, output []. Output one bounding box per instance in JSON: [{{\"bbox_2d\": [x1, y1, x2, y2], \"label\": \"...\"}}]")


def views(W, H, g):
    if g == 1:
        return [[0, 0, W, H]]
    w, h = W / (g - (g - 1) * a.overlap), H / (g - (g - 1) * a.overlap)
    return [[x * w * (1 - a.overlap), y * h * (1 - a.overlap), x * w * (1 - a.overlap) + w, y * h * (1 - a.overlap) + h] for y in range(g) for x in range(g)]


def quads(t):
    return [[float(v) for v in m] for m in re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", t)]


items = bench.load(a.bench, a.n)
mname = a.model.split("/")[-1]
out = f"/work3/monka/Hackt/boxes/{mname}/{a.bench}"
os.makedirs(out, exist_ok=True)
CK = ckpt.Ckpt(f"{out}/count_raw", dict(model=a.model, bench=a.bench, n=a.n, grids=a.grids, overlap=a.overlap, max_tokens=a.max_tokens))
todo = [it for it in items if it["qid"] not in CK.done]
for c0 in range(0, len(todo), a.chunk):
    chunk, reqs, meta = todo[c0:c0 + a.chunk], [], []
    for it in chunk:
        im = Image.open(it["path"]).convert("RGB")
        for g in [int(x) for x in a.grids.split(",")]:
            for v in views(*im.size, g):
                c = im.crop([round(z) for z in v])
                px = min(max(c.size[0] * c.size[1], 1024 * 1024), 4 * 1024 * 1024 if g == 1 else 1536 * 1024)   # whole photo as in the count tool; tiles about 1 to 1.5 MP
                c = c.resize(R.frame_size(*c.size, px), Image.LANCZOS)
                t = proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": (INST if g == 1 else PART).format(q=it["q"])}]}], tokenize=False, add_generation_prompt=True)
                reqs.append(dict(prompt=t, multi_modal_data={"image": [c]}))
                meta.append((it["qid"], g, v))
    rows = {}
    for (q, g, v), o in zip(meta, llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=a.max_tokens, repetition_penalty=1.0), use_tqdm=False)):
        vw, vh, bs = v[2] - v[0], v[3] - v[1], []
        for x1, y1, x2, y2 in quads(o.outputs[0].text):
            b = [v[0] + min(x1, x2) / 1000 * vw, v[1] + min(y1, y2) / 1000 * vh, v[0] + max(x1, x2) / 1000 * vw, v[1] + max(y1, y2) / 1000 * vh]
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                bs.append([round(z, 1) for z in b])
        rows.setdefault(q, dict(qid=q, views=[]))["views"].append(dict(g=g, v=[round(z, 1) for z in v], boxes=bs, cut=o.outputs[0].finish_reason == "length"))
    CK.add(rows.values(), list(rows))
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
json.dump({r["qid"]: r["views"] for r in CK.rows}, open(f"{out}/count_raw.json", "w"))
CK.finish()
