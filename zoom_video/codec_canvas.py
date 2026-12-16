"""Hand-made patch sets for LLaVA-OneVision-2's codec path: every visual token keeps its own (time, row, column). See fov.py."""
import sys

import numpy as np
from PIL import Image

B = 28                                                  # pixels of one visual token (2 x 2 patches of 14)
PAY = {}                                                # path -> prepared canvas


def patch_codec(model):
    """The model's codec loader returns our canvases instead of running the codec."""
    n = 0
    for k, m in list(sys.modules.items()):
        if k.endswith("codec_video_processing_llava_onevision2"):
            m.process_codec_video = lambda url, cfg: dict(PAY[str(url)], fps=2.0)
            n += 1
    if not n:
        from transformers.dynamic_module_utils import get_class_from_dynamic_module
        get_class_from_dynamic_module("codec_video_processing_llava_onevision2.CodecConfig", model, trust_remote_code=True)
        return patch_codec(model)
    return n


def blocks(pic, t, rows=None, cols=None):
    """Picture -> its tokens in reading order: pixels [n, B, B, 3], patch positions [n, 2, 2, 3]; rows / cols = position of each patch row / column."""
    x = np.asarray(pic)
    h, w = x.shape[0] // B, x.shape[1] // B
    rows, cols = np.arange(2 * h) if rows is None else np.asarray(rows), np.arange(2 * w) if cols is None else np.asarray(cols)
    px = x.reshape(h, B, w, B, 3).transpose(0, 2, 1, 3, 4).reshape(h * w, B, B, 3)
    pos = np.stack([np.full((2 * h, 2 * w), t), np.repeat(rows[:, None], 2 * w, 1), np.repeat(cols[None], 2 * h, 0)], -1)
    return px, pos.reshape(h, 2, w, 2, 3).transpose(0, 2, 1, 3, 4).reshape(h * w, 2, 2, 3)


def pack(parts, wc):
    """Tokens of all parts -> one canvas, wc tokens wide, plus row-major patch positions."""
    px, pos = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    hc = len(px) // wc
    assert hc * wc == len(px), (len(px), wc)
    cv = px.reshape(hc, wc, B, B, 3).transpose(0, 2, 1, 3, 4).reshape(hc * B, wc * B, 3)
    ps = pos.reshape(hc, wc, 2, 2, 3).transpose(0, 2, 1, 3, 4).reshape(hc * 2 * wc * 2, 3)
    return dict(images=[Image.fromarray(cv)], src_positions=ps.astype(np.int64))
