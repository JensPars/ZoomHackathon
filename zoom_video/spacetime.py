"""Does a model whose video encoder really links frames gain from a SMOOTH camera video? V*Bench, annotated boxes, a zoom / tour sampled at
T frames along one continuous path. Every arm also gets the full photo first.
  flow      the smooth video
  shuffled  the same frames in random order, as a video                       = same pixels and tokens, no flow
  groups    the groups of G frames in random order, each group still smooth    = flow inside a group only (groups - shuffled = what linking G smooth frames gives)
  stillsh   the stills in random order                                         = does order matter on the image path too
  held      only the last view of every group of G frames, held for the group  = same tokens, nothing moves inside a group
  stills    those same views as separate images with timestamps               = same tokens, image path
  allstills all T frames as separate images with timestamps                   = image path with every frame (G times the tokens)
  crops     the final view(s) as images                                       = plain zoom method
  photo     the photo only
G = frames the encoder merges into one token group (VideoChat3: 4, joint attention over space and time, then averaging).
Video-LLaVA has two separate encoders with their own weights for images and video (G = 1: no merging).
usage: python spacetime.py --model MCG-NJU/VideoChat3-4B"""
import argparse
import json
import os
import random
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import render as R  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="MCG-NJU/VideoChat3-4B")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--T", type=int, default=16)
ap.add_argument("--arms", default="photo,crops,stills,allstills,held,shuffled,flow")
ap.add_argument("--frame_px", type=int, default=448 * 448)
ap.add_argument("--suffix", default="")
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
VL = "Video-LLaVA" in a.model
G = 1 if VL else 4
a.T = min(a.T, 8) if VL else a.T
import transformers.video_processing_utils as vpu  # noqa: E402

vpu.BASE_VIDEO_PROCESSOR_DOCSTRING = getattr(vpu, "BASE_VIDEO_PROCESSOR_DOCSTRING", "")   # removed from newer transformers; VideoChat3 only uses it as help text
from transformers import AutoConfig, AutoModelForCausalLM, AutoProcessor, VideoLlavaForConditionalGeneration  # noqa: E402

if VL:
    proc = AutoProcessor.from_pretrained(a.model)
    model = VideoLlavaForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
else:
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    cfg.vision_config.attn_impl = "sdpa"
    cfg._attn_implementation = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(a.model, config=cfg, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()


def fit(im, px, u=28):
    s = (px / (im.size[0] * im.size[1])) ** 0.5
    return im.resize((max(2, round(im.size[0] * s / u)) * u, max(2, round(im.size[1] * s / u)) * u), Image.LANCZOS)


def inputs(photo, kind, fr, q):
    """kind: photo / image / video."""
    n = len(fr)
    say = {"photo": "", "image": "The first image is the full photo. The next images are views, in order, of a camera that starts on the whole photo and zooms in on the part(s) that matter for the question.\n",
           "video": "The image is the full photo. The video was made from the same photo: the camera starts on the whole photo and zooms in on the part(s) that matter for the question.\n"}[kind]
    if VL:
        t = "USER: <image>\n" + ("<video>\n" if kind == "video" else "<image>\n" * n if kind == "image" else "") + say + q + " ASSISTANT:"
        kw = dict(images=[photo] + (fr if kind == "image" else []))
        if kind == "video":
            kw["videos"] = [np.stack([np.asarray(f) for f in fr])]
        return proc(text=t, return_tensors="pt", **kw)
    sec = lambda i: f"<{(G * i + (G - 1) / 2) / 2:.1f} seconds>"  # noqa: E731
    parts = [{"type": "image"}] + ([{"type": "video"}] if kind == "video" else [x for i in range(n) for x in ({"type": "text", "text": sec(i) if n < a.T else f"<{i / 2:.1f} seconds>"}, {"type": "image"})] if kind == "image" else [])
    t = proc.apply_chat_template([{"role": "user", "content": parts + [{"type": "text", "text": say + q}]}], tokenize=False, add_generation_prompt=True)
    kw = dict(images=[photo] + (fr if kind == "image" else []))
    if kind == "video":
        kw.update(videos=[torch.from_numpy(np.stack([np.asarray(f) for f in fr])).permute(0, 3, 1, 2)], do_sample_frames=False,
                  video_metadata=[dict(fps=2.0, total_num_frames=n, duration=n / 2, frames_indices=list(range(n)))])
    return proc(text=t, do_resize=False, return_tensors="pt", **kw)


items = bench.load("vstar", a.n)
tag = f"{a.model.split('/')[-1]}_spacetime" + (f"_n{a.n}" if a.n else "") + a.suffix
CK = ckpt.Ckpt(f"{a.out}/{tag}", vars(a))
# a letter counts in every form the model may start with: "A", " A", "(A"
ids = {c: sorted({t[0] for f in (c, " " + c, "(" + c) for t in [proc.tokenizer.encode(f, add_special_tokens=False)] if len(t) == 1}) for c in "ABCDEFGHIJK"}
shown = False
for it in [x for x in items if x["qid"] not in CK.done]:
    im = Image.open(it["path"]).convert("RGB")
    photo, L, rows = fit(im, 1024 * 1024), re.findall(r"^\(([A-K])\)", it["text"], re.M), []
    path = R.render(im, R.zoom_script(it["gt"][:2]), a.frame_px, max_frames=0, ratio=1.03, pan_step=0.05)
    u = (path[0].size[0] // 28 * 28, path[0].size[1] // 28 * 28)
    flow = [path[round(i * (len(path) - 1) / (a.T - 1))].resize(u, Image.LANCZOS) for i in range(a.T)]
    last = [flow[i] for i in range(G - 1, a.T, G)]
    sh = random.Random(int(it["qid"])).sample(flow, a.T)
    A = {"photo": ("photo", []), "crops": ("image", [R.final_view(im, b, a.frame_px).resize(u, Image.LANCZOS) for b in it["gt"][:2]]), "stills": ("image", last), "allstills": ("image", flow),
         "held": ("video", [f for f in last for _ in range(G)]), "shuffled": ("video", sh), "flow": ("video", flow),
         "groups": ("video", [f for g in random.Random(int(it["qid"]) + 1).sample(range(a.T // G), a.T // G) for f in flow[g * G:g * G + G]]), "stillsh": ("image", random.Random(int(it["qid"]) + 1).sample(last, len(last)))}
    for arm in a.arms.split(","):
        x = inputs(photo, *A[arm], it["text"]).to("cuda")
        x = {k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()}
        with torch.no_grad():
            lg = model(**x, use_cache=False).logits[0, -1].float()
        p = max(L, key=lambda c: torch.logsumexp(lg[ids[c]], 0).item())
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="gt", arm=arm, nbox=len(it["gt"]), pred=p, correct=int(p == it["label"]), ptok=int(x["input_ids"].shape[1]),
                         top=proc.tokenizer.decode([int(lg.argmax())])))
        if not shown:
            print(arm, x["input_ids"].shape[1], {k: tuple(v.shape) for k, v in x.items() if torch.is_tensor(v) and k != "input_ids"}, "most likely token:", repr(rows[-1]["top"]), flush=True)
    shown = True
    CK.add(rows, [it["qid"]])
    if len(CK.done) % 20 == 0:
        print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
Z = stats.load(f"{a.out}/{tag}.jsonl")
for sub in ("all", "1 box", "2+ boxes"):
    qs = [q for q, r in Z[("gt", "photo")].items() if sub == "all" or (r["nbox"] > 1) == (sub == "2+ boxes")]
    if not qs:
        continue
    v = lambda k: np.array([Z[("gt", k)][q]["correct"] for q in qs], float)  # noqa: E731
    print(f"\n{tag} | {sub}: {len(qs)} questions")
    for k in a.arms.split(","):
        print(f"  {k:9s} {100 * v(k).mean():5.1f}  tok {np.mean([Z[('gt', k)][q]['ptok'] for q in qs]):5.0f}" + ("" if k == "flow" else "   flow - it %+.1f [%+.1f, %+.1f]" % stats.boot(v("flow") - v(k))))
