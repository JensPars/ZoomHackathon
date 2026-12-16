"""Does the container matter when a VLM gets MANY views of one photo? Same N views, same pixels, four containers:
  vid    one video, every view held for 2 frames (= one token group per view in Qwen3-VL)
  img    N separate images
  imgt   N separate images, each preceded by the timestamp text the video pathway writes (isolates text markers from "video")
  imgl   N separate images, each preceded by "View i: "           (any index text, not a time)
  imgn   N separate images, each preceded by a newline              (a separator without content)
  imgz   N separate images, each preceded by "<0.0 seconds>"        (timestamp form without order)
  sheet  one image: the N views tiled in a grid
  vid1   one video, one frame per view (neighbouring views share a token group: half the tokens)
Views = the annotated target view(s) hidden among random views of the same size that do not contain a target, in random order.
All arms also get the full image at 1 MP, first. usage: python many_views.py --model Qwen/Qwen3-VL-8B-Instruct"""
import argparse
import math
import os
import random
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import json  # noqa: E402
import render as R  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--views", default="2,4,8,16,32")
ap.add_argument("--kinds", default="vid,img,imgt,sheet,vid1")
ap.add_argument("--frame_px", type=int, default=512 * 512)
ap.add_argument("--full_px", type=int, default=1024 * 1024)
ap.add_argument("--seed", type=int, default=0, help="other random views and order")
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--suffix", default="")
ap.add_argument("--gpu_util", type=float, default=0.85)
ap.add_argument("--max_num_seqs", type=int, default=16)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
NS, KINDS = [int(x) for x in a.views.split(",")], a.kinds.split(",")
os.makedirs(a.out, exist_ok=True)

import fam  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, LLM_KW, HOLD, STAMP = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=32768, limit_mm_per_prompt={"image": 40, "video": 1}, gpu_memory_utilization=a.gpu_util,
          max_num_seqs=a.max_num_seqs, seed=0, **LLM_KW)


def fit(img, px):
    W, H = img.size
    return img if W * H <= px else img.resize(R.frame_size(W, H, px), Image.LANCZOS)


def vmeta(T):
    return {"fps": 2.0, "duration": T / 2.0, "total_num_frames": T, "frames_indices": list(range(T)), "video_backend": "opencv", "do_sample_frames": False}


def make_views(img, gts, n, qid):
    """n cameras: the target view(s) + random same-size views without a target centre, shuffled."""
    W, H = img.size
    fw, fh = R.frame_size(W, H, a.frame_px)
    tg = [R.to_cam(b, W, H, fw / fh, 1.6, fw / 2.0) for b in gts]
    rng = random.Random(int(qid) * 1000 + n + 10 ** 7 * a.seed)
    cs = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in gts]
    w, h = min(t[2] for t in tg), min(t[3] for t in tg)
    out, tries = list(tg), 0
    while len(out) < n:
        c = (rng.uniform(w / 2, W - w / 2), rng.uniform(h / 2, H - h / 2), w, h)
        tries += 1
        if tries < 500 and any(abs(x - c[0]) < w / 2 and abs(y - c[1]) < h / 2 for x, y in cs):
            continue
        out.append(c)
    rng.shuffle(out)
    return [R.cam_crop(img, c, (fw, fh)) for c in out[:n]]


def chat(parts):
    return proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)


IM, VI = {"type": "image"}, {"type": "video"}
T_ = lambda s: {"type": "text", "text": s}  # noqa: E731


def req(kind, full, vs, q):
    n = len(vs)
    if kind in ("vid", "vid1"):
        fr = [v for v in vs for _ in range(HOLD if kind == "vid" else 1)]
        t = f"The image is the full photo. The video shows {n} enlarged views of parts of the photo, one after another.\n"
        return dict(prompt=chat([IM, VI, T_(t + q)]), multi_modal_data={"image": [full], "video": [(np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))]})
    if kind == "sheet":
        c = math.ceil(math.sqrt(n))
        r, (w, h) = math.ceil(n / c), vs[0].size
        s = Image.new("RGB", (c * w, r * h))
        for i, v in enumerate(vs):
            s.paste(v, (i % c * w, i // c * h))
        t = f"The first image is the full photo. The second image shows {n} enlarged views of parts of the photo, tiled in a grid.\n"
        return dict(prompt=chat([IM, IM, T_(t + q)]), multi_modal_data={"image": [full, s]})
    t = f"The first image is the full photo. The next {n} images show enlarged views of parts of the photo, one after another.\n"
    sep = {"imgt": STAMP, "imgl": lambda i: f"View {i + 1}: ", "imgn": lambda i: "\n", "imgz": lambda i: "<0.0 seconds>",
           "imgf": lambda i: f"Frame{i + 1}: "}.get(kind)       # imgf: the text InternVL's video pathway writes
    body = [x for i in range(n) for x in ([T_(sep(i)), IM] if sep else [IM])]
    return dict(prompt=chat([IM] + body + [T_(t + q)]), multi_modal_data={"image": [full] + vs})


tag = a.model.split("/")[-1] + "_views" + (f"_n{a.n}" if a.n else "") + a.suffix
items = bench.load("vstar", a.n)
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "max_num_seqs", "chunk")})
todo, shown = [it for it in items if it["qid"] not in CK.done], bool(CK.done)
for c0 in range(0, len(todo), a.chunk):
    chunk = todo[c0:c0 + a.chunk]
    reqs, meta, sps = [], [], []
    for it in chunk:
        img = Image.open(it["path"]).convert("RGB")
        full, q = fit(img, a.full_px), it["text"]
        L = re.findall(r"^\(([A-K])\)", q, re.M)
        sp = SamplingParams(temperature=0.0, max_tokens=2, logprobs=1, structured_outputs=StructuredOutputsParams(choice=L))
        for n in NS:
            vs = make_views(img, it["gt"], n, it["qid"])
            for k in KINDS:
                r = req(k, full, vs, q)
                if "InternVL" in a.model:                    # one 448 x 448 patch per image, as for its video frames (default: up to 12 tiles per image)
                    r["mm_processor_kwargs"] = {"crop_to_patches": False}
                reqs.append(r)
                sps.append(sp)
                meta.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src=f"n{n}", arm=k))
    outs = llm.generate(reqs, sps, use_tqdm=False)
    for m, o in zip(meta, outs):
        p = o.outputs[0].text.strip()
        lp = (o.outputs[0].logprobs or [{}])[0]
        m.update(pred=p, correct=int(p == m["label"]), ptok=len(o.prompt_token_ids), conf=math.exp(lp[o.outputs[0].token_ids[0]].logprob) if lp else None)
    if not shown:                                            # what the model really receives, visual tokens collapsed
        for m, o in list(zip(meta, outs))[:len(KINDS)]:
            s = proc.tokenizer.decode(o.prompt_token_ids)
            print(m["src"], m["arm"], m["ptok"], re.sub(r"(<\|(?:image|video)_pad\|>|<IMG_CONTEXT>)+", lambda x: f"[{x.group(0).count('<')} {x.group(1)[2:7]}]", s)[:900], "\n", flush=True)
        shown = True
    CK.add(meta, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()

Rz = stats.load(f"{a.out}/{tag}.jsonl")
for n in NS:
    S = {k: {q: r["correct"] for q, r in Rz[(f"n{n}", k)].items()} for k in KINDS}
    qs = list(S[KINDS[0]])
    line = " ".join(f"{k} {100 * np.mean(list(S[k].values())):5.1f} ({np.mean([r['ptok'] for r in Rz[(f'n{n}', k)].values()]):.0f})" for k in KINDS)
    print(f"{tag} N={n:2d}: {line}")
    for k in KINDS[1:]:
        d, lo, hi = stats.boot([S[KINDS[0]][q] - S[k][q] for q in qs])
        print(f"      {KINDS[0]} - {k}: {d:+.1f} [{lo:+.1f}, {hi:+.1f}]{'' if lo <= 0 <= hi else ' *'}")
