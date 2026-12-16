"""Flicker comparison: two pictures of one scene, and a question about what differs (VDiff-Bench, 4 options). Is the difference easier to see when
the pictures alternate in a video? All arms use the same two pictures at the same size.
  pair     image 1, image 2                                              = the normal way
  pairx    the two images repeated as often as blink shows them          = token control
  sheet    the two pictures side by side in one image
  blinkt   A, B, A, B as separate images with timestamps                 = strict control for blink
  blink    A, B, A, B as a video, each held for one token group
  mix      A and B as the two frames of ONE token group (Qwen3-VL only)  = the encoder sees both at once
  diff     image 1, image 2 and the picture of |A - B|                   = the still that says where the change is
LLaVA-OneVision-2 only (codec path: both pictures in one canvas, so patches of A and B attend to each other):
  canvas   A at t = 0 and B at t = 1, at the same positions
  canvas0  the same canvas, but B's positions continue below A           = co-location removed
  delta    A, then only the tokens of B that changed, at their positions = what a codec would send
  deltat   A, then the same region of B as a crop, as separate images    = strict control for delta
usage: python blink.py --model Qwen/Qwen3-VL-8B-Instruct"""
import argparse
import json
import os
import re

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import ckpt  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--px", type=int, default=512 * 512)
ap.add_argument("--arms", default="")
ap.add_argument("--chunk", type=int, default=32)
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
OV2 = "OneVision-2" in a.model
ARMS = a.arms.split(",") if a.arms else ["pair", "pairx", "sheet", "blinkt", "blink", "diff"] + (["canvas", "canvas0", "delta", "deltat"] if OV2 else ["mix"])
ROOT = "/work3/monka/Hackt/smoke/blink"
os.makedirs(ROOT, exist_ok=True)
U = 28 if OV2 else 32                                   # pixels per visual token

import fam  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, LLM_KW, HOLD, ts = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=12288, limit_mm_per_prompt={"image": 8, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=24, seed=0,
          allowed_local_media_path=ROOT, **LLM_KW)
if OV2:
    import codec_canvas as CC
    from vllm.model_executor.models.llava_onevision2 import prepare_codec_video_input
    print("codec modules patched:", CC.patch_codec(a.model), flush=True)
IM, VI = {"type": "image"}, {"type": "video"}
T_ = lambda s: {"type": "text", "text": s}  # noqa: E731


def chat(parts):
    return proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)


def vmeta(n):
    return {"fps": 2.0, "duration": n / 2.0, "total_num_frames": n, "frames_indices": list(range(n)), "video_backend": "opencv", "do_sample_frames": False}


def changed(A, B):
    """Tokens of B that differ from A: mean absolute difference per token above both 6 grey levels and half the 98th percentile (at least one token)."""
    d = np.abs(np.asarray(A, np.float32) - np.asarray(B, np.float32)).mean(-1)
    h, w = d.shape[0] // U, d.shape[1] // U
    d = d.reshape(h, U, w, U).mean((1, 3))
    return d >= min(max(6.0, np.percentile(d, 98) / 2), d.max())


def build(arm, A, B, q, key):
    two = "The first image is picture 1 and the second image is picture 2 of the same scene.\n"
    alt = "Picture 1 and picture 2 of the same scene are shown in turn, starting with picture 1.\n"
    if arm == "pair":
        return dict(prompt=chat([IM, IM, T_(two + q)]), multi_modal_data={"image": [A, B]})
    if arm == "sheet":
        s = Image.new("RGB", (A.size[0] * 2, A.size[1]))
        s.paste(A, (0, 0))
        s.paste(B, (A.size[0], 0))
        return dict(prompt=chat([IM, T_("The left half is picture 1 and the right half is picture 2 of the same scene.\n" + q)]), multi_modal_data={"image": [s]})
    if arm in ("pairx", "blinkt"):
        ims = [A, A, B, B] if arm == "pairx" else [A, B, A, B]
        t = "Picture 1 is shown twice, then picture 2 of the same scene twice.\n" if arm == "pairx" else alt
        return dict(prompt=chat([x for i in range(4) for x in (T_(ts(i)), IM)] + [T_(t + q)]), multi_modal_data={"image": ims})
    if arm == "diff":
        d = np.abs(np.asarray(A, np.int16) - np.asarray(B, np.int16)).astype(np.float32)
        D = Image.fromarray(np.clip(d * 255 / max(d.max(), 1), 0, 255).astype(np.uint8))
        return dict(prompt=chat([IM, IM, IM, T_(two + "The third image shows where they differ (bright = changed).\n" + q)]), multi_modal_data={"image": [A, B, D]})
    if arm in ("blink", "mix"):
        fr = [p for p in (A, B, A, B) for _ in range(HOLD)] if arm == "blink" else [A, B, A, B]
        return dict(prompt=chat([VI, T_(alt + q)]), multi_modal_data={"video": [(np.stack([np.asarray(f) for f in fr]), vmeta(len(fr)))]})
    w, h = A.size[0] // U, A.size[1] // U
    if arm in ("canvas", "canvas0"):
        parts = [CC.blocks(A, 0), CC.blocks(B, 1, rows=np.arange(2 * h) + (0 if arm == "canvas" else 2 * h))]
        t = alt
    else:
        ys, xs = np.where(changed(A, B))
        y1, y2, x1, x2 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
        t = "Picture 1 is shown first, then only the part of picture 2 of the same scene that changed.\n"
        if arm == "deltat":
            c = B.crop((x1 * U, y1 * U, x2 * U, y2 * U))
            if min(c.size) < 2 * U:                     # the image path needs at least 2 x 2 tokens
                c = c.resize((max(c.size[0], 2 * U), max(c.size[1], 2 * U)), Image.LANCZOS)
            return dict(prompt=chat([T_(ts(0)), IM, T_(ts(1)), IM, T_(t + q)]), multi_modal_data={"image": [A, c]})
        px, pos = CC.blocks(B, 1)                       # the bounding region of the change, padded with whole rows so that the canvas is a rectangle
        idx = [y * w + x for y in range(y1, y2) for x in range(x1, x2)]
        extra = [k for k in range(w * h) if k not in set(idx)]
        idx = sorted(idx + extra[:(-len(idx)) % w])
        parts = [CC.blocks(A, 0), (px[idx], pos[idx])]
    k = f"{ROOT}/{key}_{arm}.mp4"
    CC.PAY[k] = CC.pack(parts, w)
    return dict(prompt=chat([VI, T_(t + q)]), multi_modal_data={"video": [prepare_codec_video_input(k)]})


items = [json.loads(x) for x in open("/work3/monka/Hackt/benchdata/vdiff/items.jsonl")]
items = items[:a.n] if a.n else items
tag = f"{a.model.split('/')[-1]}_blink" + (f"_n{a.n}" if a.n else "")
CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk")})
todo, shown = [it for it in items if it["qid"] not in CK.done], bool(CK.done)
for c0 in range(0, len(todo), a.chunk):
    chunk, reqs, meta, sps = todo[c0:c0 + a.chunk], [], [], []
    if OV2:
        CC.PAY.clear()
    for it in chunk:
        A, B = Image.open(it["a"]).convert("RGB"), Image.open(it["b"]).convert("RGB")
        s = (a.px / (A.size[0] * A.size[1])) ** 0.5
        size = (max(4, round(A.size[0] * s / U)) * U, max(4, round(A.size[1] * s / U)) * U)
        A, B = A.resize(size, Image.LANCZOS), B.resize(size, Image.LANCZOS)
        q = "What is the difference between picture 1 and picture 2?\n" + "\n".join(f"({k}) {v}" for k, v in it["choices"].items()) + "\nAnswer with the option's letter from the given choices directly."
        for arm in ARMS:
            reqs.append(build(arm, A, B, q, it["qid"]))
            sps.append(SamplingParams(temperature=0.0, max_tokens=2, logprobs=1, structured_outputs=StructuredOutputsParams(choice=list(it["choices"]))))
            meta.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src="two", arm=arm))
    outs = llm.generate(reqs, sps, use_tqdm=False)
    for m, o in zip(meta, outs):
        p = o.outputs[0].text.strip()
        m.update(pred=p, correct=int(p == m["label"]), ptok=len(o.prompt_token_ids))
    if not shown:
        for m, o in list(zip(meta, outs))[:len(ARMS)]:
            t = proc.tokenizer.decode(o.prompt_token_ids)
            print(m["arm"], m["ptok"], re.sub(r"(<\|(?:image|video)_pad\|>)+", lambda x: f"[{x.group(0).count('pad')}]", t)[60:380].replace("\n", " / "), flush=True)
        shown = True
    CK.add(meta, [it["qid"] for it in chunk])
    print(f"{len(CK.done)}/{len(items)} questions", flush=True)
with open(f"{a.out}/{tag}.jsonl", "w") as f:
    for r in CK.rows:
        f.write(json.dumps(r) + "\n")
CK.finish()
Z = stats.load(f"{a.out}/{tag}.jsonl")
qs = sorted(Z[("two", ARMS[0])])
v = lambda arm: np.array([Z[("two", arm)][q]["correct"] for q in qs], float)  # noqa: E731
print(f"\n{tag}: {len(qs)} questions")
for arm in ARMS:
    print(f"  {arm:8s} {100 * v(arm).mean():5.1f}  tok {np.mean([r['ptok'] for r in Z[('two', arm)].values()]):5.0f}   vs pair %+.1f [%+.1f, %+.1f]" % stats.boot(v(arm) - v("pair")))
for x, y in (("blink", "blinkt"), ("blink", "diff"), ("mix", "blinkt"), ("canvas", "canvas0"), ("canvas", "pair"), ("delta", "deltat"), ("delta", "pair"), ("delta", "diff")):
    if x in ARMS and y in ARMS:
        print(f"  {x} - {y}: %+.1f [%+.1f, %+.1f]" % stats.boot(v(x) - v(y)))
