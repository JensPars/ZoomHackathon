"""Patch videos for a codec-style video encoder (LLaVA-OneVision-2): the photo at t = 0, then only the patches that "change", each with its own
(time, row, column). All arms show the same photo (1 MP) and the same magnified views; only the way the encoder gets them differs.
  loupe   a magnified view opens in place: its patches sit around the target's position in the photo's own grid
  fov     sharp patches at their true coordinates in the enlarged photo; the photo's patches are spread over the same coordinates
  reset   as loupe, but the views' positions start at the top left corner            = location removed (strict control)
  sepimg  photo and views as separate images with timestamps (a crop method)          = no mixing in the encoder
  ucrops  sepimg plus one view that holds all targets
  tour    the rendered camera path as images with timestamps
  none / none4   the photo alone at 1 / 4 MP
The canvas (patches of photo and views packed together) is handed to the model's own codec path in place of the codec's output.
usage: python fov.py --boxes gt"""
import argparse
import json
import os
import re
import sys

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402
import render as R  # noqa: E402
import stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="lmms-lab-encoder/LLaVA-OneVision-2-8B-Instruct")
ap.add_argument("--bench", default="vstar")
ap.add_argument("--n", type=int, default=0)
ap.add_argument("--boxes", default="gt")
ap.add_argument("--arms", default="none,none4,sepimg,ucrops,tour,reset,loupe,fov")
ap.add_argument("--max_up", type=float, default=2.0)
ap.add_argument("--suffix", default="")
ap.add_argument("--chunk", type=int, default=16)
ap.add_argument("--gpu_util", type=float, default=0.45)
ap.add_argument("--out", default="/work3/monka/Hackt/results")
a = ap.parse_args()
ARMS, B = a.arms.split(","), 28                        # B = pixels of one visual token (2 x 2 patches of 14)
BN, _, BP = a.boxes.partition("=")
ROOT = "/work3/monka/Hackt/smoke/fov"
os.makedirs(ROOT, exist_ok=True)

import fam  # noqa: E402
from vllm import LLM, SamplingParams  # noqa: E402
from vllm.model_executor.models.llava_onevision2 import prepare_codec_video_input  # noqa: E402
from vllm.sampling_params import StructuredOutputsParams  # noqa: E402

proc, LLM_KW, _, ts = fam.load(a.model)
llm = LLM(model=a.model, max_model_len=20480, limit_mm_per_prompt={"image": 16, "video": 1}, gpu_memory_utilization=a.gpu_util, max_num_seqs=16, seed=0,
          allowed_local_media_path=ROOT, **LLM_KW)
PAY = {}                                                # path -> prepared canvas


def patch_codec():
    """The model's codec loader returns our canvases instead of running the codec."""
    n = 0
    for k, m in list(sys.modules.items()):
        if k.endswith("codec_video_processing_llava_onevision2"):
            m.process_codec_video = lambda url, cfg: dict(PAY[str(url)], fps=2.0)
            n += 1
    if not n:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        get_class_from_dynamic_module("codec_video_processing_llava_onevision2.CodecConfig", a.model, trust_remote_code=True)
        return patch_codec()
    return n


def grid(W, H, px):
    """Even numbers of tokens (columns, rows) with the photo's aspect and about px pixels."""
    s = (px / (W * H)) ** 0.5
    return max(4, round(W * s / B / 2) * 2), max(4, round(H * s / B / 2) * 2)


def blocks(pic, t, rows, cols):
    """Picture -> its tokens in reading order: pixels [n, B, B, 3] and patch positions [n, 2, 2, 3]; rows / cols = position of each patch row / column."""
    x = np.asarray(pic)
    h, w = x.shape[0] // B, x.shape[1] // B
    px = x.reshape(h, B, w, B, 3).transpose(0, 2, 1, 3, 4).reshape(h * w, B, B, 3)
    pos = np.stack([np.full((2 * h, 2 * w), t), np.repeat(np.asarray(rows)[:, None], 2 * w, 1), np.repeat(np.asarray(cols)[None], 2 * h, 0)], -1)
    return px, pos.reshape(h, 2, w, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h * w, 2, 2, 3)


def pack(parts, wc):
    """Tokens of all parts -> one canvas, wc tokens wide, plus row-major patch positions."""
    px, pos = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    hc = len(px) // wc
    assert hc * wc == len(px), (len(px), wc)
    cv = px.reshape(hc, wc, B, B, 3).transpose(0, 2, 1, 3, 4).reshape(hc * B, wc * B, 3)
    ps = pos.reshape(hc, wc, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(hc * 2 * wc * 2, 3)
    return dict(images=[Image.fromarray(cv)], src_positions=ps.astype(np.int64))


def chat(parts):
    return proc.apply_chat_template([{"role": "user", "content": parts}], tokenize=False, add_generation_prompt=True)


IM, VI = {"type": "image"}, {"type": "video"}
T_ = lambda s: {"type": "text", "text": s}  # noqa: E731
TXT = "First the whole photo is shown, then enlarged views of the part(s) of the photo that matter for the question.\n"


def build(arm, img, bx, q, qid):
    W, H = img.size
    wb, hb = grid(W, H, 1024 * 1024)
    photo = img.resize((wb * B, hb * B), Image.LANCZOS)
    if arm in ("none", "none4"):
        w4, h4 = grid(W, H, 3.9e6)
        return dict(prompt=chat([IM, T_(q)]), multi_modal_data={"image": [photo if arm == "none" else img.resize((w4 * B, h4 * B), Image.LANCZOS)]})
    rw, rh = wb // 2, max(2, round(hb / 2 / 2) * 2)      # a view: half the photo's width and height in tokens
    fw, fh = rw * B, rh * B
    cams = [R.to_cam(b, W, H, fw / fh, 1.6, fw / a.max_up) for b in bx]
    vw = max(c[2] for c in cams)                        # one magnification for all targets, so they share one coordinate system
    cams = [R.clamp((c[0], c[1], vw, vw * fh / fw), W, H) for c in cams]
    views = [R.cam_crop(img, c, (fw, fh)) for c in cams]
    if arm in ("sepimg", "ucrops", "tour"):
        if arm == "ucrops" and len(bx) > 1:
            u = [min(b[0] for b in bx), min(b[1] for b in bx), max(b[2] for b in bx), max(b[3] for b in bx)]
            views = [R.cam_crop(img, R.to_cam(u, W, H, fw / fh, 1.6, fw / a.max_up), (fw, fh))] + views
        if arm == "tour":
            views = [R.cam_crop(img, c, (fw, fh)) for c in R.cam_path(img, R.zoom_script(bx), fw * fh, max_frames=16, max_up=a.max_up)[1::2]]
        ims = [photo] + views
        return dict(prompt=chat([x for i in range(len(ims)) for x in (T_(ts(i)), IM)] + [T_(TXT + q)]), multi_modal_data={"image": ims})
    if arm == "fov":
        s = fw / vw                                     # enlarged-photo pixels per source pixel
        parts = [blocks(photo, 0, np.round(np.arange(2 * hb) * (H * s / 14) / (2 * hb)), np.round(np.arange(2 * wb) * (W * s / 14) / (2 * wb)))]
        off = [(round((c[1] - c[3] / 2) * s / 14), round((c[0] - c[2] / 2) * s / 14)) for c in cams]
    else:
        parts = [blocks(photo, 0, np.arange(2 * hb), np.arange(2 * wb))]
        off = [(0, 0) if arm == "reset" else (min(max(round(c[1] / H * 2 * hb) - rh, 0), 2 * hb - 2 * rh), min(max(round(c[0] / W * 2 * wb) - rw, 0), 2 * wb - 2 * rw)) for c in cams]
    parts += [blocks(v, i + 1, np.arange(2 * rh) + oy, np.arange(2 * rw) + ox) for i, (v, (oy, ox)) in enumerate(zip(views, off))]
    key = f"{ROOT}/{a.bench}_{BN}_{qid}_{arm}{a.suffix}.mp4"
    PAY[key] = pack(parts, wb)
    return dict(prompt=chat([VI, T_(TXT + q)]), multi_modal_data={"video": [prepare_codec_video_input(key)]})


if __name__ == "__main__":
    print("codec modules patched:", patch_codec(), flush=True)
    items = bench.load(a.bench, a.n)
    BX = json.load(open(BP))["res"] if BP else None
    tag = f"{a.model.split('/')[-1]}_fov_{a.bench}_{BN}" + (f"_n{a.n}" if a.n else "") + a.suffix
    os.makedirs(a.out, exist_ok=True)
    CK = ckpt.Ckpt(f"{a.out}/{tag}", {k: v for k, v in vars(a).items() if k not in ("gpu_util", "chunk")})
    todo, shown = [it for it in items if it["qid"] not in CK.done], bool(CK.done)
    for c0 in range(0, len(todo), a.chunk):
        chunk, reqs, meta, sps = todo[c0:c0 + a.chunk], [], [], []
        PAY.clear()
        for it in chunk:
            img = Image.open(it["path"]).convert("RGB")
            bx = (it["gt"] if BX is None else BX[it["qid"]]["boxes"])[:2]
            L = it.get("choices") or re.findall(r"^\(([A-K])\)", it["text"], re.M)
            for arm in ARMS:
                reqs.append(build(arm, img, bx, it["text"], it["qid"]))
                sps.append(SamplingParams(temperature=0.0, max_tokens=2, logprobs=1, structured_outputs=StructuredOutputsParams(choice=list(L))))
                meta.append(dict(qid=it["qid"], cat=it["cat"], label=it["label"], src=BN, arm=arm, nbox=len(bx)))
        outs = llm.generate(reqs, sps, use_tqdm=False)
        for m, o in zip(meta, outs):
            p, lp = o.outputs[0].text.strip(), (o.outputs[0].logprobs or [{}])[0]
            m.update(pred=p, correct=int(p == m["label"]), ptok=len(o.prompt_token_ids), conf=float(np.exp(lp[o.outputs[0].token_ids[0]].logprob)) if lp else None)
        if not shown:
            for m, o in list(zip(meta, outs))[:len(ARMS)]:
                s = proc.tokenizer.decode(o.prompt_token_ids)
                print(m["arm"], m["ptok"], re.sub(r"(<\|(?:image|video)_pad\|>)+", lambda x: f"[{x.group(0).count('pad')}]", s)[60:420].replace("\n", " / "), flush=True)
            shown = True
        CK.add(meta, [it["qid"] for it in chunk])
        print(f"{len(CK.done)}/{len(items)} questions", flush=True)
    with open(f"{a.out}/{tag}.jsonl", "w") as f:
        for r in CK.rows:
            f.write(json.dumps(r) + "\n")
    CK.finish()
    Z = stats.load(f"{a.out}/{tag}.jsonl")
    for sub in ("all", "1 box", "2+ boxes"):
        gs = stats.groups(a.bench, [q for q, r in Z[(BN, ARMS[0])].items() if sub == "all" or (r["nbox"] > 1) == (sub == "2+ boxes")])
        print(f"\n{tag} | {sub}: {len(gs)} questions")
        v = lambda arm: np.array([np.mean([Z[(BN, arm)][q]["correct"] for q in g]) for g in gs])  # noqa: E731
        for arm in ARMS:
            print(f"  {arm:7s} {100 * v(arm).mean():5.1f}  tok {np.mean([r['ptok'] for r in Z[(BN, arm)].values()]):6.0f}" + "".join(
                "   vs %s %+.1f [%+.1f, %+.1f]" % (ref, *stats.boot(v(arm) - v(ref))) for ref in ("sepimg", "reset") if ref in ARMS and ref != arm))
