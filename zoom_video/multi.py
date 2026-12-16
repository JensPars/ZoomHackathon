"""Film in parallel, answer as one: several different films of one photo, each read on its own (optionally with its own short reasoning), and the
scores of the answer letter averaged over all of them (ThinkMerge, arXiv 2512.02874, with videos instead of reasoning traces only).
Films differ in WHERE they look (the spot the model points at; the spot found by object name) and HOW CLOSE (margin around the spot).
  <src>@<margin>        film only, direct answer; about 1,000 tokens each
  think:<src>#k         film only, k-th sampled reasoning, then the answer
  photo, think:photo#k  the plain photo, direct / with sampled reasoning   = ThinkMerge without any film (control)
Every row keeps the probabilities of all options, so merging is done afterwards (analyze_multi.py). usage: python multi.py --bench hrbench4k"""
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
ap.add_argument("--bench", default="hrbench4k")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--margins", default="1.2,1.6,3,6")
ap.add_argument("--k", type=int, default=4, help="sampled reasonings per film")
ap.add_argument("--think", type=int, default=256)
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--frames", type=int, default=8)
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--suffix", default="")
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
MG = [float(x) for x in a.margins.split(",")]

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, KW, HOLD, _ = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=12288, limit_mm_per_prompt={"image": 1, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=32, seed=0, **KW)
chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)  # noqa: E731
DESC = "The video was made from one still photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
END = re.compile(r"Answer with the option's letter from the given choices directly\.")
name = a.model.split("/")[-1]
bd = f"/work3/monka/Hackt/boxes/{name}" + (f"/{a.bench}" if a.bench != "vstar" else "")
BX = {s: json.load(open(f"{bd}/{f}.json"))["res"] for s, f in (("ask", "ask_4m"), ("names", "one_4m"))}
items = bench.load(a.bench, a.n)
tag = name + (f"_{a.bench}" if a.bench != "vstar" else "") + "_multi" + (f"_n{a.n}" if a.n else "") + a.suffix
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk")})


def film(im, bs, m):
    fr = R.render_cached(im, R.zoom_script(bs), a.frame_px, a.frames, max_up=4.0, margin=m)
    fr = fr if HOLD == 2 else fr[::2]
    n = len(fr)
    return (np.stack([np.asarray(f) for f in fr]), {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False})


def dist(o, L):
    d = {}
    for v in o.outputs[0].logprobs[0].values():
        t = (v.decoded_token or "").strip()
        d[t] = d.get(t, 0) + math.exp(v.logprob)
    return {x: round(d.get(x, 0), 6) for x in L}


todo = [it for it in items if it["qid"] not in CK.done]
for c0 in range(0, len(todo), a.chunk):
    chunk = todo[c0:c0 + a.chunk]
    direct, think = [], []                                # (item, arm, letters, request)
    for it in chunk:
        im = R.photo(it["path"])
        L = list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))
        q = it["text"]
        qt, n = END.subn("Think step by step in a few sentences, then give the answer.", q)
        assert n == 1
        W, H = im.size
        ph = im if W * H <= 4 * 1024 * 1024 else R.resized(im, R.frame_size(W, H, 4 * 1024 * 1024))
        mk = lambda kind, mm, t: dict(prompt=chat([{"type": kind}, {"type": "text", "text": (DESC if kind == "video" else "") + t}]), multi_modal_data={kind: [mm]})  # noqa: E731
        direct.append((it, "photo", L, mk("image", ph, q)))
        think.append((it, "think:photo", L, mk("image", ph, qt)))
        for s, B in BX.items():
            bs = B[it["qid"]]["boxes"][:2]
            for m in MG:
                direct.append((it, f"{s}@{m:g}", L, mk("video", film(im, bs, m), q)))
            think.append((it, f"think:{s}", L, mk("video", film(im, bs, 1.6), qt)))
    sp = lambda L: SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=L))  # noqa: E731
    rows = []

    def add(it, arm, L, o, extra=None):
        d = dist(o, L)
        p = max(d, key=d.get)
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="multi", arm=arm, pred=p, correct=int(p == it["label"]), conf=d[p], dist=d, ptok=len(o.prompt_token_ids), **(extra or {})))
    for (it, arm, L, _), o in zip(direct, llm.generate([x[3] for x in direct], [sp(x[2]) for x in direct], use_tqdm=False)):
        add(it, arm, L, o)
    if a.k:
        th = llm.generate([x[3] for x in think], SamplingParams(n=a.k, temperature=a.temp, top_p=0.95, max_tokens=a.think, seed=0), use_tqdm=False)
        fin = [(it, f"{arm}#{k}", L, dict(r, prompt=r["prompt"] + c.text.rstrip() + "\n\nFinal answer: "), len(c.token_ids)) for (it, arm, L, r), o in zip(think, th) for k, c in enumerate(o.outputs)]
        for (it, arm, L, _, nt), o in zip(fin, llm.generate([x[3] for x in fin], [sp(x[2]) for x in fin], use_tqdm=False)):
            add(it, arm, L, o, dict(written=nt))
    CK.add(rows, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
print("done")
