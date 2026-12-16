"""Free resolution? A video encoder that merges G frames into one frame's tokens is given one photo as G slightly shifted samplings, so that together
the frames hold G times the pixels, for the tokens of one picture. No zoom, no boxes: the whole photo, at equal tokens.
  img     the photo at B pixels, as an image
  hold    the same picture held for G frames                        = video path, no new pixels (strict control)
  phase   G interleaved samplings of the photo at G x B pixels      = every pixel of the bigger photo is in exactly one frame
  jitter  the photo at B pixels, G times, shifted by half a pixel   = softer version of the same idea
  parts   G different parts of the photo at G x B pixels            = same pixels as phase, but the frames do not show the same thing
  big     the photo at G x B pixels, as an image                    = upper bound, G times the tokens
usage: python phases.py --model MCG-NJU/VideoChat3-4B --bench vstar --budget 1.0      (G = 4; Qwen3-VL: G = 2)"""
import argparse
import json
import os
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="MCG-NJU/VideoChat3-4B")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--budget", type=float, default=1.0, help="pixels of the plain photo in MP (one visual token = 28 x 28, Qwen3-VL 32 x 32)")
ap.add_argument("--arms", default="img,hold,phase,jitter,parts,big")
ap.add_argument("--suffix", default="")
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
QW = "Qwen3-VL" in a.model
G, U = (2, 32) if QW else (4, 28)
import transformers.video_processing_utils as vpu  # noqa: E402

vpu.BASE_VIDEO_PROCESSOR_DOCSTRING = getattr(vpu, "BASE_VIDEO_PROCESSOR_DOCSTRING", "")
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor  # noqa: E402

if QW:
    proc = AutoProcessor.from_pretrained(a.model)
    model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="cuda").eval()
else:
    proc = AutoProcessor.from_pretrained(a.model, trust_remote_code=True)
    cfg = AutoConfig.from_pretrained(a.model, trust_remote_code=True)
    cfg.vision_config.attn_impl = cfg._attn_implementation = "sdpa"
    model = AutoModelForCausalLM.from_pretrained(a.model, config=cfg, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=True).eval()


def inputs(pics, q, say=""):
    vid = isinstance(pics, list)
    t = proc.apply_chat_template([{"role": "user", "content": [{"type": "video" if vid else "image"}, {"type": "text", "text": say + q}]}], tokenize=False, add_generation_prompt=True)
    if not vid:
        return proc(text=t, images=[pics], do_resize=False, return_tensors="pt")
    n = len(pics)
    md = dict(fps=2.0, total_num_frames=n, duration=n / 2, frames_indices=list(range(n)))
    return proc(text=t, videos=[torch.from_numpy(np.stack([np.asarray(f) for f in pics])).permute(0, 3, 1, 2)], do_sample_frames=False, do_resize=False, video_metadata=[md], return_tensors="pt")


def views(im):
    W, H = im.size
    s = (a.budget * 1024 * 1024 / (W * H)) ** 0.5
    w, h = max(2, round(W * s / U)) * U, max(2, round(H * s / U)) * U            # the plain photo
    gx, gy = (2, 2) if G == 4 else (2, 1)
    big = im.resize((w * gx, h * gy), Image.LANCZOS)
    b = np.asarray(big)
    off = [(0, 0), (1, 0), (1, 1), (0, 1)] if G == 4 else [(0, 0), (1, 0)]       # neighbours in time differ by one pixel step
    sx, sy = W / w, H / h
    small = im.resize((w, h), Image.LANCZOS)
    jit = [im.resize((w, h), Image.BILINEAR, box=(min(dx * sx / gx, W - 1), min(dy * sy / gy, H - 1), W, H)) for dx, dy in off]
    return dict(img=small, hold=[small] * G, phase=[Image.fromarray(b[dy::gy, dx::gx]) for dx, dy in off], jitter=jit,
                parts=[big.crop((dx * w, dy * h, dx * w + w, dy * h + h)) for dx, dy in off], big=big if not QW else im.resize((w * 2, h * 1), Image.LANCZOS))


SAY = dict(img="", big="", hold="The video shows one still photo.\n", phase="The video shows one still photo.\n", jitter="The video shows one still photo.\n",
           parts="The video shows the parts of one photo, one after another.\n")
items = bench.load(a.bench, a.n)
tag = f"{a.model.split('/')[-1]}_phases_{a.bench}_{a.budget:g}mp" + (f"_n{a.n}" if a.n else "") + a.suffix
CK = ckpt.Ckpt(f"{a.out}/{tag}", vars(a))
ids = {c: sorted({t[0] for f in (c, " " + c, "(" + c) for t in [proc.tokenizer.encode(f, add_special_tokens=False)] if len(t) == 1}) for c in "ABCDEFGHIJK"}
shown = False
for it in [x for x in items if x["qid"] not in CK.done]:
    V, rows = views(Image.open(it["path"]).convert("RGB")), []
    L = it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M)
    for arm in a.arms.split(","):
        x = inputs(V[arm], it["text"], SAY[arm]).to("cuda")
        x = {k: (v.to(torch.bfloat16) if torch.is_tensor(v) and v.is_floating_point() else v) for k, v in x.items()}
        with torch.no_grad():
            lg = model(**x, use_cache=False, logits_to_keep=1).logits[0, -1].float() if QW else model(**x, use_cache=False).logits[0, -1].float()
        sc = torch.stack([torch.logsumexp(lg[ids[c]], 0) for c in L]).softmax(0)
        p = L[int(sc.argmax())]
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="photo", arm=arm, pred=p, correct=int(p == it["label"]), conf=float(sc.max()), ptok=int(x["input_ids"].shape[1])))
        if not shown:
            print(arm, "tokens", rows[-1]["ptok"], "most likely:", repr(proc.tokenizer.decode([int(lg.argmax())])), flush=True)
    shown = True
    CK.add(rows, [it["qid"]])
    if len(CK.done) % 40 == 0:
        print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
Z = stats.load(f"{a.out}/{tag}.jsonl")
gs = stats.groups(a.bench, Z[("photo", a.arms.split(",")[0])])
v = lambda k: np.array([np.mean([Z[("photo", k)][q]["correct"] for q in g]) for g in gs])  # noqa: E731
print(f"\n{tag}: {len(gs)} questions")
for k in a.arms.split(","):
    print(f"  {k:7s} {100 * v(k).mean():5.1f}  tok {np.mean([r['ptok'] for r in Z[('photo', k)].values()]):5.0f}" + "".join("   vs %s %+.1f [%+.1f, %+.1f]" % (o, *stats.boot(v(k) - v(o))) for o in ("img", "hold") if o in a.arms and o != k))
