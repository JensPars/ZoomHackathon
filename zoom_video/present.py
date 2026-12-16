"""How should zoomed-in evidence be presented to a VLM? Same boxes, same view size; every arm = full photo (1 MP) + the views below, as separate
images with the same timestamp text (equal to a video of held views in Qwen3-VL, see feat_check.py), same wording unless stated.
  crops    the final view of each target (what crop-based zoom methods give)
  cropsx   the same final views repeated up to the tour's number of views           = token control
  union    one view that holds all targets
  ucrops   union view, then the final views
  coords   crops, with the text position of every view in the photo                  = layout as text
  marks    crops, with the targets outlined and numbered in the full photo           = layout as marks
  ladder   for each target, views zooming in from the full photo; no view joins the targets
  tour     the rendered camera path (full -> A -> both -> B), every second frame
  tourshuf the tour's views in random order                                           = does the path matter
  tourcam  the tour, told that it is a camera moving over the photo                   = does saying so matter
  tourvid  tourcam as an actual video
usage: python present.py --model Qwen/Qwen3-VL-8B-Instruct --boxes gt   (or --boxes name=path.json)"""
import argparse
import json
import math
import os
import random
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import render as R  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--data", default="")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--boxes", default="gt")
ap.add_argument("--arms", default="none,crops,cropsx,union,ucrops,coords,marks,ladder,tour,tourshuf,tourcam,tourvid")
ap.add_argument("--max_boxes", type=int, default=2)
ap.add_argument("--full_px", type=int, default=1024 * 1024)
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--max_num_seqs", type=int, default=16)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
ARMS = a.arms.split(",")
BN, _, BP = a.boxes.partition("=")

import fam  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, LLM_KW, HOLD, ts = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=24576, limit_mm_per_prompt={"image": 24, "video": 1}, gpu_memory_utilization=a.gpu_util,
          max_num_seqs=a.max_num_seqs, seed=0, **LLM_KW)
IM, VI = {"type": "image"}, {"type": "video"}
T_ = lambda s: {"type": "text", "text": s}  # noqa: E731


def fit(img, px):
    W, H = img.size
    return img if W * H <= px else img.resize(R.frame_size(W, H, px), Image.LANCZOS)


def chat(parts):
    return proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)


def build(arm, img, full, bx, q, qid):
    W, H = img.size
    fw, fh = R.frame_size(W, H, a.frame_px)
    ar = fw / fh
    if arm == "none" or not bx:
        return dict(prompt=chat([IM, T_(q)]), multi_modal_data={"image": [full]})
    fin = [R.to_cam(b, W, H, ar, 1.6, fw / 2.0) for b in bx]
    uni = R.to_cam([min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx)], W, H, ar, 1.6, fw / 2.0)
    path = R.cam_path(img, R.zoom_script(bx), a.frame_px, max_frames=16)[1::2]
    note, first = "", full
    if arm in ("crops", "coords", "marks"):
        cams = fin
    elif arm == "cropsx":
        cams = [fin[i * len(fin) // len(path)] for i in range(len(path))] if len(path) > len(fin) else fin
    elif arm == "union":
        cams = [uni]
    elif arm == "ucrops":
        cams = [uni] + fin if len(bx) > 1 else fin
    elif arm == "ladder":
        fc, k = R.to_cam((0, 0, W, H), W, H, ar, 1.0, 0), max(1, len(path) // len(fin))
        cams = [R.clamp(R.interp(fc, c, (i + 1) / k), W, H) for c in fin for i in range(k)]
    else:
        cams = path
    if arm == "tourshuf":
        cams = random.Random(int(re.sub(r"\D", "", str(qid)) or 0)).sample(cams, len(cams))
    vs = [R.cam_crop(img, c, (fw, fh)) for c in cams]
    if arm == "coords":                                      # Qwen3-VL's own 0-1000 box convention
        note = "".join(f"The view at {ts(i)[1:-1]} is the region [{round((c[0] - c[2] / 2) / W * 1000)}, {round((c[1] - c[3] / 2) / H * 1000)}, "
                       f"{round((c[0] + c[2] / 2) / W * 1000)}, {round((c[1] + c[3] / 2) / H * 1000)}] of the photo (x1, y1, x2, y2; 0-1000).\n" for i, c in enumerate(cams))
    if arm == "marks":
        first = full.copy()
        d, sx, sy = ImageDraw.Draw(first), full.size[0] / W, full.size[1] / H
        f = ImageFont.load_default(size=max(18, full.size[0] // 40))
        for i, c in enumerate(cams):
            r = [max(0, (c[0] - c[2] / 2) * sx), max(0, (c[1] - c[3] / 2) * sy), min(full.size[0] - 1, (c[0] + c[2] / 2) * sx), min(full.size[1] - 1, (c[1] + c[3] / 2) * sy)]
            d.rectangle(r, outline=(255, 230, 0), width=max(2, full.size[0] // 350))
            d.text((r[0] + 4, r[1] + 2), str(i + 1), fill=(255, 230, 0), font=f, stroke_width=2, stroke_fill=(0, 0, 0))
        note = "In the full photo, the region of each view is outlined and numbered in the order of the views.\n"
    if arm == "tourvid":
        fr = np.stack([np.asarray(v) for v in vs for _ in range(HOLD)])
        n = len(fr)
        vm = {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False}
        t = "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
        return dict(prompt=chat([IM, VI, T_(t + q)]), multi_modal_data={"image": [full], "video": [(fr, vm)]})
    t = ("The first image is the full photo. The next images are frames, in order, of a camera that starts on the whole photo and zooms in on the part(s) that matter for the question.\n"
         if arm == "tourcam" else "The first image is the full photo. The next image(s) show enlarged views of the part(s) of the photo that matter for the question.\n")
    body = [x for i in range(len(vs)) for x in (T_(ts(i)), IM)]
    return dict(prompt=chat([IM] + body + [T_(t + note + q)]), multi_modal_data={"image": [first] + vs})


items = bench.load_dir(a.data, a.n) if a.data else bench.load(a.bench, a.n)
BX = json.load(open(BP))["res"] if BP else None
boxes = lambda it: (it["gt"] if BX is None else BX[it["qid"]]["boxes"])[:a.max_boxes]  # noqa: E731
name = os.path.basename(a.data.rstrip("/")) if a.data else a.bench
tag = f"{a.model.split('/')[-1]}_present_{name}_{BN}" + (f"_n{a.n}" if a.n else "")
os.makedirs(a.out, exist_ok=True)
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "max_num_seqs", "chunk")})
todo = [it for it in items if it["qid"] not in CK.done]
for c0 in range(0, len(todo), a.chunk):
    chunk = todo[c0:c0 + a.chunk]
    reqs, meta, sps = [], [], []
    for it in chunk:
        img = Image.open(it["path"]).convert("RGB")
        full, bx = fit(img, a.full_px), boxes(it)
        L = it.get("choices") or it.get("letters") or re.findall(r"^\(([A-K])\)", it["text"], re.M)
        sp = SamplingParams(temperature=0.0, max_tokens=2, logprobs=1, structured_outputs=StructuredOutputsParams(choice=list(L)))
        for arm in ARMS:
            reqs.append(build(arm, img, full, bx, it["text"], it["qid"]))
            sps.append(sp)
            meta.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src=BN, arm=arm, nbox=len(bx)))
    for m, o in zip(meta, llm.generate(reqs, sps, use_tqdm=False)):
        p, lp = o.outputs[0].text.strip(), (o.outputs[0].logprobs or [{}])[0]
        m.update(pred=p, correct=int(p == m["label"]), ptok=len(o.prompt_token_ids), conf=math.exp(lp[o.outputs[0].token_ids[0]].logprob) if lp else None)
    CK.add(meta, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()

Z = stats.load(f"{a.out}/{tag}.jsonl")
ref = "crops"
for sub in ("all", "1 box", "2+ boxes"):
    qs = [q for q, r in Z[(BN, ARMS[0])].items() if sub == "all" or (r["nbox"] > 1) == (sub == "2+ boxes")]
    if not qs:
        continue
    gs = stats.groups(name, qs)
    print(f"\n{tag} | {sub}: {len(gs)} questions")
    for arm in ARMS:
        D = Z[(BN, arm)]
        d, lo, hi = stats.boot([np.mean([D[q]["correct"] - Z[(BN, ref)][q]["correct"] for q in g]) for g in gs])
        print(f"  {arm:9s} {100 * np.mean([np.mean([D[q]['correct'] for q in g]) for g in gs]):5.1f}  tok {np.mean([D[q]['ptok'] for q in qs]):6.0f}   vs {ref} {d:+5.1f} [{lo:+.1f}, {hi:+.1f}]{'' if lo <= 0 <= hi else ' *'}")
