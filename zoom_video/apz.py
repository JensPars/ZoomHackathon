"""Answer, point, zoom, in its lean form: two calls that share the photo (the second call reuses the first one's cached photo tokens), a short
first reply (answer + regions, no labels), then a small zoom tour. The first answer's confidence is saved, so a run also shows what stopping
early on easy questions would cost. usage: python apz.py --bench zoombench"""
import argparse
import json
import math
import os
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import fam  # noqa: E402
import render as R  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="zoombench")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--photo_px", type=int, default=4 * 1024 * 1024, help="the photo is resized (also enlarged) to this many pixels, for both calls")
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--max_frames", type=int, default=8)
ap.add_argument("--max_up", type=float, default=4.0)
ap.add_argument("--suffix", default="")
ap.add_argument("--chunk", type=int, default=24)
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, LLM_KW, HOLD, _ = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=16384, limit_mm_per_prompt={"image": 1, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=16, seed=0, **LLM_KW)
IM, VI = {"type": "image"}, {"type": "video"}
chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)  # noqa: E731
T_ = lambda s: {"type": "text", "text": s}  # noqa: E731
ASK = ('\nAnswer the question, and give the bounding box of every image region you need to look at to be sure (one per object, at most 3), as compact JSON: '
       '{"answer":"<option letter>","regions":[[x1,y1,x2,y2]]}')
DESC = "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"


def first(o, letters):
    """Answer letter of the first call and its probability."""
    for t, lp in zip(o.outputs[0].token_ids, o.outputs[0].logprobs):
        s = (lp[t].decoded_token or "").strip(' "(')
        if s in letters:
            return s, math.exp(lp[t].logprob)
    return "", 0.0


items = bench.load(a.bench, a.n)
tag = f"{a.model.split('/')[-1]}" + (f"_{a.bench}" if a.bench != "vstar" else "") + "_apz" + (f"_n{a.n}" if a.n else "") + a.suffix
os.makedirs(a.out, exist_ok=True)
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk")})
todo = [it for it in items if it["qid"] not in CK.done]
for c0 in range(0, len(todo), a.chunk):
    chunk = todo[c0:c0 + a.chunk]
    ims = [Image.open(it["path"]).convert("RGB") for it in chunk]
    ph = [im.resize(R.frame_size(*im.size, a.photo_px), Image.LANCZOS) for im in ims]
    let = [list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M)) for it in chunk]
    o1 = llm.generate([dict(prompt=chat([IM, T_(it["text"].rsplit("\n", 1)[0] + ASK)]), multi_modal_data={"image": [p]}) for it, p in zip(chunk, ph)],
                      SamplingParams(temperature=0.0, max_tokens=100, logprobs=1), use_tqdm=False)
    r2, sp, rows = [], [], []
    for it, im, p, L, o in zip(chunk, ims, ph, let, o1):
        W, H = im.size
        bs = []
        for q in re.findall(r"(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)\s*,\s*(-?\d+\.?\d*)", o.outputs[0].text):
            x1, y1, x2, y2 = map(float, q)
            b = [max(0, min(x1, x2) / 1000 * W), max(0, min(y1, y2) / 1000 * H), min(W, max(x1, x2) / 1000 * W), min(H, max(y1, y2) / 1000 * H)]
            if b[2] - b[0] >= 2 and b[3] - b[1] >= 2:
                bs.append(b)
        found, bs = bool(bs), bs[:2] or [[W * .25, H * .25, W * .75, H * .75]]
        fr = R.render(im, R.zoom_script(bs), a.frame_px, max_frames=a.max_frames, max_up=a.max_up)
        fr = fr if HOLD == 2 else fr[::2]
        n = len(fr)
        vm = {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False}
        r2.append(dict(prompt=chat([IM, VI, T_(DESC + it["text"])]), multi_modal_data={"image": [p], "video": [(np.stack([np.asarray(f) for f in fr]), vm)]}))
        sp.append(SamplingParams(temperature=0.0, max_tokens=2, logprobs=1, structured_outputs=StructuredOutputsParams(choice=L)))
        f1, c1 = first(o, L)
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="apz", arm="apz", first=f1, first_conf=c1, found=found, boxes=[[round(v) for v in b] for b in bs],
                         ptok1=len(o.prompt_token_ids), out1=len(o.outputs[0].token_ids)))
    for m, o in zip(rows, llm.generate(r2, sp, use_tqdm=False)):
        t = o.outputs[0].token_ids[0]
        m.update(pred=o.outputs[0].text.strip(), conf=math.exp(o.outputs[0].logprobs[0][t].logprob), ptok=len(o.prompt_token_ids), cached=o.num_cached_tokens)
        m["correct"] = int(m["pred"] == m["label"])
    CK.add(rows, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
Z = {r["qid"]: r for r in CK.rows}
gs = stats.groups(a.bench, Z)
m = lambda f: 100 * np.mean([np.mean([f(Z[q]) for q in g]) for g in gs])  # noqa: E731
print(f"{tag}: first answer {m(lambda r: r['first'] == r['label']):.1f}, after the zoom {m(lambda r: r['correct']):.1f}; regions found {m(lambda r: r['found']):.1f}%; "
      f"new tokens {np.mean([r['ptok1'] + r['out1'] + r['ptok'] - (r['cached'] or 0) for r in Z.values()]):.0f} (cached {np.mean([r['cached'] or 0 for r in Z.values()]):.0f})")
for t in (0.8, 0.9, 0.95, 0.99, 0.999):
    print(f"  stop after one call when the first answer is at least {t}: accuracy {m(lambda r: (r['first'] == r['label']) if r['first_conf'] >= t else r['correct']):.1f}, stops on {m(lambda r: r['first_conf'] >= t):.0f}%")
