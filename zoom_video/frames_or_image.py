"""Is it better to show a photo as many frames or as one image, at the SAME number of visual tokens?
Every arm gets T megapixels in total (1 MP = about 1,000 tokens). K views come from one camera path (whole photo -> the spot(s) the model itself pointed at).
  photo          K = 1, the whole photo at T
  close          K = 1, only the last view (all pointed spots together) at T                     = best single image
  grid  K        K views of T/K each, tiled in ONE image                                         = same pixels, image
  imgs  K        the same K views as separate images, with the same time labels as the video     = same pixels, many images
  video K        the same K views as a video (each view held, so features equal those of images) = same pixels, video
  smooth K       2K different frames, K token groups (neighbouring frames share tokens)          = same tokens, twice the frames (Qwen3-VL only)
Fixed before any result: main test = video 4 minus grid 4 at 1 MP (same pixels, same tokens); second = video 4 minus photo; third = video 4 minus imgs 4.
usage: python frames_or_image.py --bench vstar"""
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

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--boxes", default="ask_4m", help="box file of the 8B model (the same boxes for every arm and model)")
ap.add_argument("--arms", default="photo:1,close:1,grid2:1,grid4:1,grid8:1,grid16:1,imgs2:1,imgs4:1,imgs8:1,video2:1,video4:1,video8:1,video16:1,smooth4:1,smooth8:1,photo:4,close:4,grid4:4,imgs4:4,video4:4,video16:4")
ap.add_argument("--chunk", type=int, default=12)
ap.add_argument("--suffix", default="")
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
MP = 1024 * 1024
TILE = {2: (2, 1), 4: (2, 2), 8: (4, 2), 16: (4, 4)}      # columns, rows
ARMS = [(re.match(r"[a-z]+", x).group(), int(re.search(r"\d+(?=:)", x).group()) if re.search(r"\d+(?=:)", x) else 1, float(x.split(":")[1])) for x in a.arms.split(",")]

from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, KW, HOLD, STAMP = fam.load(a.model)
if HOLD == 1:
    ARMS = [x for x in ARMS if x[0] != "smooth"]
llm = LLM(model=a.model, max_model_len=12288, limit_mm_per_prompt={"image": 8, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=24, seed=0, **KW)
chat = lambda parts: proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)  # noqa: E731
WHAT = {"photo": "", "close": "The image is a close-up of the part(s) of a larger photo that matter for the question.\n",
        "grid": "The image shows {k} views of one still photo side by side, in reading order: first the whole photo, then closer and closer to the part(s) that matter for the question.\n",
        "imgs": "The images show {k} views of one still photo, in order: first the whole photo, then closer and closer to the part(s) that matter for the question.\n",
        "video": "The video shows {k} views of one still photo, in order: first the whole photo, then closer and closer to the part(s) that matter for the question.\n"}
WHAT["smooth"] = WHAT["video"]


def script(bs, k):
    """Two spots and few views: go to the view that holds both; otherwise the usual tour."""
    if len(bs) == 2 and k <= 2:
        return R.zoom_script([[min(bs[0][0], bs[1][0]), min(bs[0][1], bs[1][1]), max(bs[0][2], bs[1][2]), max(bs[0][3], bs[1][3])]])
    return R.zoom_script(bs)


def views(im, bs, k, px):
    if len(bs) == 2 and k == 4:                           # exactly: whole, first, both, second
        W, H = im.size
        fw, fh = R.frame_size(W, H, px)
        return [R.cam_crop(im, R.to_cam(s["box"] or (0, 0, W, H), W, H, fw / fh, 1.6 if s["box"] else 1.0, fw / 4.0), (fw, fh)) for s in R.zoom_script(bs)]
    v = R.render_cached(im, script(bs, k), px, k, max_up=4.0)
    return (v + [v[-1]] * k)[:k]


def vid(fr):
    n = len(fr)
    return (np.stack([np.asarray(f) for f in fr]), {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False})


def make(im, bs, arm, k, T, text):
    d = WHAT[arm].format(k=k if arm != "smooth" else 2 * k)
    if arm in ("photo", "close"):
        p = R.resized(im, R.frame_size(*im.size, T * MP)) if arm == "photo" else R.render_cached(im, script(bs, 1), T * MP, 2, max_up=4.0)[-1]
        return dict(prompt=chat([{"type": "image"}, {"type": "text", "text": d + text}]), multi_modal_data={"image": [p]})
    v = views(im, bs, 2 * k if arm == "smooth" else k, T * MP / k)
    if arm == "grid":
        c, r = TILE[k]
        if im.size[0] > im.size[1] and k in (2, 8):       # keep the sheet close to square
            c, r = r, c
        w, h = v[0].size
        s = Image.new("RGB", (w * c, h * r))
        for i, p in enumerate(v):
            s.paste(p, (w * (i % c), h * (i // c)))
        return dict(prompt=chat([{"type": "image"}, {"type": "text", "text": d + text}]), multi_modal_data={"image": [s]})
    if arm == "imgs":
        parts = [x for i in range(k) for x in ({"type": "text", "text": STAMP(i)}, {"type": "image"})]
        return dict(prompt=chat(parts + [{"type": "text", "text": d + text}]), multi_modal_data={"image": v})
    return dict(prompt=chat([{"type": "video"}, {"type": "text", "text": d + text}]), multi_modal_data={"video": [vid(v if arm == "smooth" else [p for p in v for _ in range(HOLD)])]})


items = bench.load(a.bench, a.n)
B = json.load(open("/work3/monka/Hackt/boxes/Qwen3-VL-8B-Instruct/" + (f"{a.bench}/" if a.bench != "vstar" else "") + a.boxes + ".json"))["res"]
tag = a.model.split("/")[-1] + f"_foi_{a.bench}" + (f"_n{a.n}" if a.n else "") + a.suffix
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk")})
for c0 in range(0, len(items), a.chunk):
    J = []
    chunk = [it for it in items[c0:c0 + a.chunk] if it["qid"] not in CK.done]
    if not chunk:
        continue
    for it in chunk:
        im = R.photo(it["path"])
        L = list(it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M))
        bs = B[it["qid"]]["boxes"][:2] or [[im.size[0] * .25, im.size[1] * .25, im.size[0] * .75, im.size[1] * .75]]
        J += [(it, f"{arm}{k if arm not in ('photo', 'close') else ''}:{T:g}", L, make(im, bs, arm, k, T, it["text"])) for arm, k, T in ARMS]
    o = llm.generate([j[3] for j in J], [SamplingParams(temperature=0.0, max_tokens=2, logprobs=20, structured_outputs=StructuredOutputsParams(choice=j[2])) for j in J], use_tqdm=False)
    rows = []
    for (it, arm, L, _), r in zip(J, o):
        d = {}
        for v in r.outputs[0].logprobs[0].values():
            t = (v.decoded_token or "").strip()
            d[t] = d.get(t, 0) + math.exp(v.logprob)
        d = {x: round(d.get(x, 0), 6) for x in L}
        p = max(d, key=d.get)
        rows.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="foi", arm=arm, pred=p, correct=int(p == it["label"]), conf=d[p], dist=d, ptok=len(r.prompt_token_ids)))
    CK.add(rows, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
print("done")
