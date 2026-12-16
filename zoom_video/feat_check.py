"""Is a view held for two video frames the same thing as that view sent as an image? Compares the vision encoder's outputs (Qwen3-VL), and
measures how close the features of a pair of DIFFERENT views are to the features of the pixel average of the two views."""
import json

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

import render as R

M = "Qwen/Qwen3-VL-2B-Instruct"
proc = AutoProcessor.from_pretrained(M)
vis = Qwen3VLForConditionalGeneration.from_pretrained(M, dtype=torch.float32).model.visual.eval()
items = json.load(open("/work3/monka/Hackt/boxes/noise/shift_05.json"))["res"]
import bench  # noqa: E402
cos = lambda a, b: torch.nn.functional.cosine_similarity(a, b, dim=-1).mean().item()  # noqa: E731


def out(x):
    o = vis(x["pixel_values" if "pixel_values" in x else "pixel_values_videos"].float(), grid_thw=x["image_grid_thw" if "image_grid_thw" in x else "video_grid_thw"])
    return o.pooler_output if hasattr(o, "pooler_output") and o.pooler_output is not None else o[0]


def img(v):
    r = out(proc.image_processor(images=[v], return_tensors="pt", do_resize=False))
    return torch.cat(list(r)) if isinstance(r, (tuple, list)) else r


def vid(fr):
    r = out(proc.video_processor(videos=[np.stack([np.asarray(f) for f in fr])], return_tensors="pt", do_resize=False, do_sample_frames=False))
    return torch.cat(list(r)) if isinstance(r, (tuple, list)) else r


S = []
with torch.no_grad():
    for it in bench.load("vstar", 8):
        im = Image.open(it["path"]).convert("RGB")
        W, H = im.size
        a = R.final_view(im, it["gt"][0], 256 * 256)
        b = R.final_view(im, [W * .1, H * .1, W * .2, H * .2], 256 * 256)
        ia, ib, n = img(a), img(b), None
        held = vid([a, a, b, b])
        n = len(ia)
        mix = vid([a, b])
        avg = img(Image.fromarray(((np.asarray(a, np.float32) + np.asarray(b, np.float32)) / 2).round().astype(np.uint8)))
        S.append([cos(held[:n], ia), cos(held[n:], ib), (held[:n] - ia).abs().max().item(), cos(mix, avg), cos(mix, ia), cos(mix, ib)])
S = np.array(S)
print("held view in a video vs the same view as an image: cosine %.4f / %.4f, largest absolute difference %.2e" % (S[:, 0].mean(), S[:, 1].mean(), S[:, 2].max()))
print("pair of different views: cosine to the pixel-averaged image %.3f, to view A %.3f, to view B %.3f" % tuple(S[:, 3:].mean(0)))
