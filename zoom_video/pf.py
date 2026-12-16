"""Point and Film, the whole method in one pass, for any Qwen3-VL size. Every answer keeps the scores of all options, so versions can be combined afterwards.
  photo       the plain photo at --photo_mp                        photo16   the plain photo at 16 MP (only with --p16)
  A           photo + film of the place(s) the model points at (whole question); middle of the photo if it points nowhere
  Af          that film alone
  N           photo + film of the objects found by name
  A4          photo + film of up to 4 places (only where it points at more than 2)
  think:A     like A, but the model first writes a short reasoning
  think:photo the same without a film (control)
usage: python pf.py --model Qwen/Qwen3-VL-32B-Instruct-FP8 --bench vstar"""
import argparse
import json
import math
import os
import re
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import fam  # noqa: E402
import render as R  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-32B-Instruct-FP8")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--photo_mp", type=float, default=4)
ap.add_argument("--point_mp", type=float, default=4)
ap.add_argument("--p16", type=int, default=0)
ap.add_argument("--think", type=int, default=300, help="longest reasoning in tokens (0 = skip)")
ap.add_argument("--max_len", type=int, default=20480)
ap.add_argument("--k", type=int, default=2, help="reasonings of each kind in the lean version")
ap.add_argument("--frame_mp", type=float, default=1)
ap.add_argument("--lean", type=int, default=0, help="1 = only the photo and the method itself: A, with the object names asked only where it points nowhere")
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--seqs", type=int, default=12)
ap.add_argument("--suffix", default="")
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
MP = 1024 * 1024

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, KW, HOLD, _ = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=a.max_len, limit_mm_per_prompt={"image": 1, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=a.seqs, seed=0, **KW)
chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)  # noqa: E731
BOTH = "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
ONLY = "The video was made from one still photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
ASK = ('\nAnswer the question, and give the bounding box of every image region you need to look at to be sure (one per object, at most 4), in JSON: '
       '{"answer": "<option letter or number>", "regions": [{"bbox_2d": [x1, y1, x2, y2], "label": "..."}]}')
END = re.compile(r"Answer with the option's letter from the given choices directly\.")
QUAD = re.compile(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)")


def boxes(t, W, H):
    out = []
    for q in QUAD.findall(t):
        x1, y1, x2, y2 = map(float, q)
        b = [max(0, min(x1, x2) / 1000 * W), max(0, min(y1, y2) / 1000 * H), min(W, max(x1, x2) / 1000 * W), min(H, max(y1, y2) / 1000 * H)]
        if b[2] - b[0] >= 2 and b[3] - b[1] >= 2 and b not in out:
            out.append(b)
    return out


def script(bs):
    """1 or 2 places as before; 3 or 4: whole photo, then each place in turn."""
    return R.zoom_script(bs) if len(bs) <= 2 else [{"box": None, "hold": 1}] + [{"box": b, "hold": 1} for b in bs]


def film(im, bs, nf=8):
    fr = R.render_cached(im, script(bs), a.frame_mp * MP, nf, max_up=4.0)
    n = len(fr)
    return (np.stack([np.asarray(f) for f in fr]), {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False})


def dist(o, L):
    d = {}
    for v in o.outputs[0].logprobs[0].values():
        t = (v.decoded_token or "").strip()
        d[t] = d.get(t, 0) + math.exp(v.logprob)
    return {x: round(d.get(x, 0), 6) for x in L}


items = bench.load(a.bench, a.n)
tag = a.model.split("/")[-1] + f"_pf_{a.bench}" + (f"_n{a.n}" if a.n else "") + a.suffix
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk", "seqs", "max_len")})
T0 = time.time()
sp = lambda n: SamplingParams(temperature=0.0, max_tokens=n)  # noqa: E731
gen = lambda r, s: llm.generate(r, s, use_tqdm=False) if r else []  # noqa: E731
for c0 in range(0, len(items), a.chunk):
    chunk = [it for it in items[c0:c0 + a.chunk] if it["qid"] not in CK.done]
    if not chunk:
        continue
    X = []
    for it in chunk:
        im = R.photo(it["path"])
        W, H = im.size
        s = lambda mp: R.resized(im, R.frame_size(W, H, mp * MP)) if W * H > mp * MP or mp > 4 else im  # noqa: E731
        X.append(dict(it=it, im=im, ph=s(a.photo_mp), pt=s(a.point_mp), L=list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))))
    img = lambda p, t: dict(prompt=chat([{"type": "image"}, {"type": "text", "text": t}]), multi_modal_data={"image": [p]})  # noqa: E731
    o1 = gen([img(x["pt"], x["it"]["text"].rsplit("\n", 1)[0] + ASK) for x in X], sp(300))
    o2 = gen([dict(prompt=chat([{"type": "text", "text": f"Question about an image: {x['it']['q']}\nWhich objects must be found in the image to answer this question? Reply only with a JSON list of short object names, e.g. [\"red car\"] or [\"cup\", \"table\"]."}])) for x in X], sp(60))
    J = []
    for x, r, n in zip(X, o1, o2):
        W, H = x["im"].size
        x["reply"], x["A"] = r.outputs[0].text, boxes(r.outputs[0].text, W, H)[:4]
        x["names"] = re.findall(r'"([^"]+)"', n.outputs[0].text)[:2] or [x["it"]["q"].rstrip("?")]
        x["N"] = []
        J += [(x, k) for k in x["names"]] if not (a.lean and x["A"]) else []
    for (x, k), r in zip(J, gen([img(x["pt"], f'Locate the {k} in the image. Output its bounding box in JSON format: [{{"bbox_2d": [x1, y1, x2, y2], "label": "{k}"}}]. If there are several, output all of them.') for x, k in J], sp(200))):
        x["N"] += boxes(r.outputs[0].text, *x["im"].size)[:1]
    D, TH = [], []
    for x in X:
        W, H = x["im"].size
        mid = [[W * .25, H * .25, W * .75, H * .75]]
        q = x["it"]["text"]
        both = lambda bs, t, nf=8: dict(prompt=chat([{"type": "image"}, {"type": "video"}, {"type": "text", "text": BOTH + t}]), multi_modal_data={"image": [x["ph"]], "video": [film(x["im"], bs, nf)]})  # noqa: E731,B023
        A, N = x["A"][:2] or (x["N"][:2] if a.lean else []) or mid, x["N"][:2] or mid
        if a.lean:
            D += [(x, "photo", img(x["ph"], q)), (x, "A", both(A, q))]
            if a.think:                                  # a.k reasonings of each kind, sampled (the first one greedy)
                qt = END.sub("Think step by step in a few sentences, then give the answer.", q)
                TH += [(x, f"{n}#{k}", r) for n, r in (("think:A", both(A, qt)), ("think:photo", img(x["ph"], qt))) for k in range(a.k)]
            continue
        D += [(x, "photo", img(x["ph"], q)), (x, "A", both(A, q)), (x, "N", both(N, q)),
              (x, "Af", dict(prompt=chat([{"type": "video"}, {"type": "text", "text": ONLY + q}]), multi_modal_data={"video": [film(x["im"], A)]}))]
        if len(x["A"]) > 2:
            D.append((x, "A4", both(x["A"], q, 10)))
        if a.p16:
            D.append((x, "photo16", img(R.resized(x["im"], R.frame_size(W, H, 16 * MP)), q)))
        if a.think:
            qt = END.sub("Think step by step in a few sentences, then give the answer.", q)
            TH += [(x, "think:A", both(A, qt)), (x, "think:photo", img(x["ph"], qt))]
    ans = lambda x: SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=x["L"]))  # noqa: E731
    if TH:
        th = gen([r for *_, r in TH], [sp(a.think) if not k.endswith(("#1", "#2", "#3")) else SamplingParams(temperature=0.7, top_p=0.95, max_tokens=a.think, seed=int(k[-1])) for _, k, _ in TH])
        D += [(x, k, dict(r, prompt=r["prompt"] + o.outputs[0].text.rstrip() + "\n\nFinal answer: ")) for (x, k, r), o in zip(TH, th)]
    rows = []
    for (x, k, _), o in zip(D, gen([r for *_, r in D], [ans(x) for x, *_ in D])):
        d = dist(o, x["L"])
        p = max(d, key=d.get)
        it = x["it"]
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="pf", arm=k, pred=p, correct=int(p == it["label"]), conf=d[p], dist=d, ptok=len(o.prompt_token_ids),
                         **(dict(A=[[round(v) for v in b] for b in x["A"]], N=[[round(v) for v in b] for b in x["N"]], names=x["names"], reply=x["reply"]) if k == "photo" else {})))
    CK.add(rows, [x["it"]["qid"] for x in X])
    print(f"[{time.time() - T0:.0f}s] {len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
print("done")
