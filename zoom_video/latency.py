"""Wall-clock time, calls and tokens per question, for every method, one question at a time on a GPU with nothing else on it. Runs the real
scripts with chunk size 1 against one shared vLLM engine; a question's time covers reading the photo, rendering, all model calls and parsing.
The first question of every run is dropped (warm-up) and all caches are cleared between runs.
usage: CUDA_VISIBLE_DEVICES=1 python latency.py --out results/latency_8B.json"""
import argparse
import json
import os
import runpy
import shutil
import sys
import time

os.environ.setdefault("HF_HOME", "/work3/monka/.CACHE")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np  # noqa: E402
import vllm  # noqa: E402

import bench  # noqa: E402
import ckpt  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
ap.add_argument("--n", type=int, default=26)
ap.add_argument("--out", default="/work3/monka/Hackt/results/latency_8B.json")
ap.add_argument("--only", default="")
a = ap.parse_args()
N = a.model.split("/")[-1]
TMP = "/work3/monka/Hackt/smoke/lat"
engine = vllm.LLM(model=a.model, max_model_len=32768, limit_mm_per_prompt={"image": 48, "video": 1}, gpu_memory_utilization=0.85, seed=0)
cur, log = dict(tok=0, out=0, calls=0), []
gen0 = engine.generate


def generate(prompts, *x, **k):
    o = gen0(prompts, *x, **k)
    cur["calls"] += len(o)
    cur["tok"] += sum(len(r.prompt_token_ids) for r in o)
    cur["out"] += sum(len(c.token_ids) for r in o for c in r.outputs)
    return o


engine.generate = generate
vllm.LLM = lambda *x, **k: engine
init0, add0 = ckpt.Ckpt.__init__, ckpt.Ckpt.add


def mark():
    log.append((time.perf_counter(), dict(cur)))


def init(self, *x, **k):
    init0(self, *x, **k)
    mark()


def add(self, *x, **k):
    mark()
    add0(self, *x, **k)


ckpt.Ckpt.__init__, ckpt.Ckpt.add = init, add


def run(script, args):
    """Per-question seconds, calls, prompt tokens, output tokens (warm-up question dropped)."""
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    engine.reset_mm_cache()
    engine.llm_engine.reset_encoder_cache()
    engine.reset_prefix_cache()
    log.clear()
    sys.argv = [script, "--model", a.model, "--n", str(a.n), "--out", TMP] + args
    runpy.run_path(script, run_name="__main__")
    d = [(t2 - t1, c2["calls"] - c1["calls"], c2["tok"] - c1["tok"], c2["out"] - c1["out"]) for (t1, c1), (t2, c2) in zip(log, log[1:])][1:]
    assert len(d) == a.n - 1, (len(d), a.n)
    return np.array(d, float)


B = f"/work3/monka/Hackt/boxes/{N}"
V = lambda b, *x: ("vstar_zoom.py", ["--bench", b, "--chunk", "1", "--dump", "0", *x])  # noqa: E731
L = lambda s: ("refine_loc.py", ["--bench", "zoombench", "--chunk_q", "1", "--strategies", s])  # noqa: E731
M = lambda m: ("baselines.py", ["--bench", "zoombench", "--chunk", "1", "--max_steps", "8", "--methods", m])  # noqa: E731
box = lambda n, f: ["--src", n, "--boxes_file", f"{n}={B}/zoombench/{f}.json"]  # noqa: E731
PARTS = {
    "warmup": V("zoombench", "--src", "gt", "--arms", "img4"),
    "plain_1": V("zoombench", "--src", "gt", "--arms", "img"),
    "plain_4": V("zoombench", "--src", "gt", "--arms", "img4"),
    "plain_16": V("zoombench", "--src", "gt", "--arms", "imgup16"),
    "ask_find": L("ask@4m"),
    "ask_small": V("zoombench", *box("ask", "ask_4m"), "--max_up", "4", "--arms", "img4+vid"),
    "ask_big": V("zoombench", *box("ask", "ask_4m"), "--max_up", "4", "--frame_px", "1048576", "--max_frames", "8", "--arms", "img4+vid"),
    "ask_crop": V("zoombench", *box("ask", "ask_4m"), "--max_up", "4", "--frame_px", "1048576", "--max_frames", "8", "--arms", "img4+crop"),
    "zoomrefine": M("zoomrefine4"),
    "names_find": L("one@4m"),
    "names_tour": V("zoombench", *box("one4m", "one_4m"), "--arms", "img+vid"),
    "tiles_find": L("tiles@1m:0.5:2:2"),
    "tiles_tour": V("zoombench", *box("tiles", "tiles_1m_0.5_2_2"), "--arms", "img+vid"),
    "zoomeye": M("zoomeye_d1"),
    "count_plain_1": V("pixmocount", "--src", "gt", "--arms", "img"),
    "count_plain_4": V("pixmocount", "--src", "gt", "--arms", "imgup4"),
    "count_image": V("pixmocount", "--src", "inst", "--arms", "crop"),
    "count_video": V("pixmocount", "--src", "inst", "--arms", "vid"),
    "think_16": V("zoombench", "--src", "gt", "--arms", "imgup16", "--cot", "512"),
    "apz": ("apz.py", ["--bench", "zoombench", "--chunk", "1"]),
    "binary_find": L("bin@2m:0.25:1"),
    "colour_find": L("som@1m:0.15:1"),
    "paths3_find": L("ask@4m:3"),
    "scan": V("zoombench", "--src", "snake2", "--arms", "img+vid"),
    "director": V("zoombench", "--src", "director", "--arms", "img+dir"),
}
out = json.load(open(a.out)) if os.path.exists(a.out) else {}
for k, (script, args) in PARTS.items():
    if k in out or (a.only and k not in a.only.split(",")):
        continue
    d = run(script, args)
    if k == "warmup":
        continue
    out[k] = dict(sec=d[:, 0].tolist(), calls=d[:, 1].mean(), prompt=d[:, 2].mean(), output=d[:, 3].mean(), n=len(d))
    json.dump(out, open(a.out, "w"))                      # saved after every method
    print(f"TIMED {k:14s} median {np.median(d[:, 0]):6.2f} s  mean {d[:, 0].mean():6.2f} s  calls {d[:, 1].mean():5.1f}  prompt tokens {d[:, 2].mean():7.0f}  output {d[:, 3].mean():5.0f}", flush=True)
if "objects" not in out:                                  # the short text call that names the objects (part of every object-name search)
    from transformers import AutoProcessor
    proc, T = AutoProcessor.from_pretrained(a.model), []
    for it in bench.load("zoombench", a.n):
        t = proc.apply_chat_template([{"role": "user", "content": [{"type": "text", "text": f"Question about an image: {it['q']}\nWhich objects must be found in the image to answer this question? "
                                                                    'Reply only with a JSON list of short object names, e.g. ["red car"] or ["cup", "table"].'}]}], tokenize=False, add_generation_prompt=True)
        s = time.perf_counter()
        o = gen0([dict(prompt=t)], vllm.SamplingParams(temperature=0.0, max_tokens=60), use_tqdm=False)[0]
        T.append((time.perf_counter() - s, len(o.prompt_token_ids), len(o.outputs[0].token_ids)))
    T = np.array(T[1:])
    out["objects"] = dict(sec=T[:, 0].tolist(), calls=1, prompt=T[:, 1].mean(), output=T[:, 2].mean(), n=len(T))
    json.dump(out, open(a.out, "w"))
print("done", flush=True)
