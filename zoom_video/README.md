# Zoom video vs zoomed-in image on V* (Qwen3-VL 2B / 4B / 8B)

> **Final method and results: Point and Film.** Open `onepage/index.html`. To reproduce every number: [`REPRODUCE.md`](REPRODUCE.md). Every finding, including what failed: [`FINDINGS.md`](FINDINGS.md). To continue the work: [`CONTINUE.md`](CONTINUE.md).
> Qwen3-VL 8B: V\* 94.8, ZoomBench 66.8, HR-Bench 4K 85.4, HR-Bench 8K 83.5. Everything below is the history of the project.

Does showing a VLM a code-rendered video of an image (every pixel real) beat showing it images? First tests on V*Bench (191 questions), Qwen3-VL Instruct in vLLM, one greedy pass, answer constrained to the option letters.

Plan for the whole idea (tool catalog, director interface, experiment matrix, research questions, reading list): `plan/index.html` (claude.ai artifact: https://claude.ai/artifact/ETZpqWcoEdkBcXK6gxVgBK).

Report with all numbers, paired tests and worked examples (input, box, camera path, crop, playable videos, every model's answer): open `report/index.html` in a browser (also published as a claude.ai artifact, visible inside the DTU organization: https://claude.ai/artifact/ATZTFguS3wJPc6zpegcHWt).

## Current state (16 December 2026)

**Read this first: the tables further down use the plain photo at 1 to 4 MP as baseline. Enlarging the photo to 16 MP lifts plain 8B on V\* to 92.7, so most V\* gains listed there do not hold against the fair baseline.** The report (`report/index.html`) has intervals, controls, speed and examples; new results carry a "New" badge.

| Qwen3-VL 8B | ZoomBench | V\* | Time per question | Calls |
|---|---|---|---|---|
| Plain photo, 16 MP | 55.8 | 92.7 | 3.3 s | 1 |
| Zoom-Refine (our re-implementation) | 63.9 | 86.9 | 0.9 s | 2 |
| **Answer, point, zoom** (`jobs/ask.sh`) | **66.5** to 66.8 | 95.3 | 1.8 s | 2 |
| Tile search + tour | 62.6 | **98.4** | 5.1 s | 69 |

- **Answer, point, zoom**: one call gives a first answer and the regions to look at (chosen from the whole question), code renders a zoom tour, the model answers again. Its lead over Zoom-Refine on ZoomBench (+2.9) is not significant. A leaner version is `apz.py`.
- **Count video** (`render.count_frames`): PixMo-Count 79.2 against 66.8 for the best plain setting; fails above about 20 objects.
- **Is it the video?** On models with one shared encoder for images and video (Qwen3-VL, Qwen2.5-VL, InternVL3.5) the same views as images with timestamps do as well (`many_views.py`, `feat_check.py`). Through the codec video path of LLaVA-OneVision-2, sending only the changed patches beats the same part as an image by 3.2 points on two-picture questions, though showing both pictures twice as images does as well (`blink.py`). Models with a space-time or separate video encoder: `spacetime.py`, in progress.
- **Fixed in advance**: `PREREG_zoombench.md` and `analyze_zoombench.py`. ZoomBench has since been used for development.
- **Speed**: `latency.py` times the real scripts one question at a time on an idle H100.
- **Running things**: `jobs/worker.sh <gpu> [slot]` works through `jobs/queue.txt`; every script resumes from its checkpoint after a kill.

## Results so far

| | 2B | 4B | 8B |
|---|---|---|---|
| Greedy, full image 1 MP | 69.1 | 70.7 | 71.2 |
| Greedy, full image native (≤4 MP) | 76.4 | 81.7 | 84.3 |
| Oracle box: full image + zoomed-in crop | 82.2 | 93.2 | 92.1 |
| Oracle box: full image + zoom video | 90.6 | 95.3 | 97.4 |
| Own one-shot box (1 MP): full image + crop | 75.9 | 84.3 | 84.3 |
| Own one-shot box (1 MP): full image + zoom video | 82.7 | 83.8 | 83.8 |
| No box, snake scan video (native-res views, each view one frame pair) | 78.0 | 85.9 | 88.5 |
| No box, the same snake frames as images (same tokens) | 70.2 | 81.2 | 85.3 |

- With oracle boxes the zoom video beats the crop (+8.4 / +2.1 / +5.2), all on relative-position questions; the same frames as separate images do about as well, so there the extra views help, not the video input.
- Snake scan: the paired video beats its own frames as images at equal tokens (+7.9 / +4.7 / +3.1, p = 0.02 / 0.02 / 0.07). One frame per view (Qwen3-VL fuses each frame pair into one token group) is 9 to 12 points worse.

## Closing the gap between predicted and oracle boxes (`refine_loc.py`)

The model lists the objects named in the question (text-only call; annotation names never used), then searches for each:

- **Refine**: next view = λ · (box × 3, ≥160 px) + (1 − λ) · current view, re-localize inside it (≤1 MP, ≤3× upsampling), keep the box nearest the previous one.
- **Stack**: every first-round box is a stack entry, each is refined, the leaf with the highest P(yes) for "Is there a <object> in this image?" wins.
- **Tile search**: the yes/no check on every native-resolution snake view (16 to 30 per image); top 2 tiles + 2 full-image boxes are stack entries, refined 2 rounds, yes/no picks the winner.

| Box source (2B / 4B / 8B) | Target inside zoom view | Full image + crop | Full image + zoom video |
|---|---|---|---|
| Oracle (V* annotation) | 100 / 100 / 100 | 82.2 / 93.2 / 92.1 | 90.6 / 95.3 / 97.4 |
| One shot, 1 MP | 83.3 / 89.8 / 87.8 | 75.9 / 84.3 / 84.3 | 82.7 / 83.8 / 83.8 |
| One shot, native ≤4 MP | 92.7 / 95.1 / 96.3 | 79.1 / 88.0 / 88.0 | 89.0 / 89.0 / 91.6 |
| Refine from native, λ 0.5, 3 rounds | 93.9 / 95.5 / 96.3 | 80.1 / 88.5 / 88.5 | 88.0 / 90.1 / 93.2 |
| **Tile search** | **96.7 / 99.6 / 99.2** | **81.7 / 93.2 / 91.1** | **90.1 / 94.8 / 98.4** |

Tile search vs oracle, paired McNemar on 191 questions: crop −0.5 / +0.0 / −1.0, zoom video −0.5 / −0.5 / +1.0, none significant (one-shot native vs oracle zoom video: 4B −6.3, p = 0.004; 8B −5.8, p = 0.013). Cost of the tile search: about 54 calls per question, mostly one-token yes/no checks, 25.0k (4B) / 25.8k (8B) prompt tokens, about 7.5× one native-resolution image. A search-trajectory video (camera follows the search's own views) scores 89.5 / 95.3 / 97.4. Methods were compared on dev (even question ids) and the held-out half (odd ids) agrees; still, every number here is on V* itself, so confirm on another benchmark (HR-Bench, MME-RealWorld) before trusting the exact gaps.

## Accuracy vs number of frames (oracle box)

![accuracy vs frames](report/frames.png)

Every video starts on the full view and ends on the same zoomed-in view; N frames are taken evenly from a fine camera path (about 1.03x zoom per frame), so fewer frames means bigger jumps (N = 2 is a straight cut). Shuffled frames: the same N frames in random order. Shuffled pairs: Qwen3-VL merges every two consecutive frames into one token group, so the order of whole pairs is shuffled while each pair stays intact.

- In order, full image + video: 2 frames 67.0 / 72.3 / 72.3 (2B / 4B / 8B), 8 frames 89.0 / 94.8 / 92.7, 16 frames 92.1 / 94.2 / 96.9, then flat. 8B with the video alone reaches 99.0 at 32 frames.
- Shuffling single frames loses at every N >= 4 for every model (2 to 9 points; significant on its own at 4B 4 and 8 frames, 2B and 8B 16 frames). Shuffling whole pairs costs nothing (never significant).
- So the order of the views is not what the model uses; what hurts is merging two unrelated views into one token group, which is also why a straight cut (full view and crop in one token group) does badly. More frames also means more tokens (N/2 x 260); the shuffled versions use the same frames and tokens.

Reproduce: `vstar_zoom.py --src gt --suffix _frames --arms "img,img+vid@2,vid@2,img+vid@4s,..."` (arm `<base>@<N>[s|p]`), then `make_report.py` and `plot_frames.py`.

## Still video vs image (same pixels, two paths)

Qwen3-VL has one vision encoder (2B 407M, 4B 415M, 8B 576M parameters; no video-specific weights). Its first layer reads two frames at once and a still image is copied into both, so a 2-frame video of the same picture gives the encoder identical pixels; only the prompt differs (video placeholder, timestamps, time positions).

| Still video vs image, same pixels (2B / 4B / 8B) | Accuracy difference | Identical answers |
|---|---|---|
| Full image 1 MP, 2 frames | -0.5 / -4.2 (p = 0.04) / +2.6 | 96 / 93 / 94% |
| Full image native, 2 frames | -2.1 / 0.0 / -1.0 | 95 / 91 / 97% |
| Oracle crop, 2 frames | -0.5 / +1.6 / 0.0 | 91 / 96 / 96% |
| 16-frame still video vs the image given 8 times | +3.1 / -1.6 / +5.2 (p = 0.013) | 87 / 92 / 92% |

The identical image prompt agrees with itself on 99 to 100% of questions across runs, so the video path does flip 3 to 9% of answers, but the flips go both ways: no consistent accuracy change for a single picture (2 of 18 tests at p < 0.05, about chance). The video gains come from what the frames show and how they are packed.

## TreeBench (tile search on a second benchmark)

`prep_treebench.py` writes TreeBench (405 questions, `HaochenWang/TreeBench`) in the V* folder layout, with its `target_instances` as the oracle boxes; `vstar_zoom.py` and `refine_loc.py` take it with `--data`. `jobs/treebench_tiles.sh` is one LSF job (DTU HPC, one A100) that converts the data, runs the one-shot 4 MP and tile-search box searches, answers with the plain image, oracle, one-shot and tile-search boxes, and scores with `score_treebench.py` (overall, Perception / Reasoning, the 10 categories, box mIoU).

```
mkdir -p logs && N=20 bsub < zoom_video/jobs/treebench_tiles.sh   # smoke test, first 20 questions
mkdir -p logs && bsub < zoom_video/jobs/treebench_tiles.sh        # all 405
```

TreeBench differences to keep in mind: up to 11 options (answers A to F); the 68 Perception/OCR questions have the question and options only in the image (the text says "Recognize the question and options in the image and answer it."), so the allowed letters come from the `multi-choice options` column and the object-naming step has no object names to work with; 78 questions have 3 or more targets while the search keeps at most 2 objects, which caps their mIoU; index 330 has its option columns split wrongly in the TSV and is re-read from the full options text.

## Search methods, HR-Bench, trajectory (work in progress)

Localization on V* (share of annotated targets inside the final zoom view; 4B / 8B): one shot 1 MP 89.8 / 87.8; one shot native 95.1 / 96.3; binary search (yes/no per half) 92.7 / 93.5, at 2 MP 96.3 / 96.7, beam 2 96.7 / 97.1; drawn-line binary search 82.4 / 90.2; coloured-box grid (set-of-mark) 59.6 / 70.2 (86.1 for 8B at 4 MP); attention peaks (WILMA / ViCrop style, `attn_loc.py`) top-3 + 2 full-image candidates 97.6 (4B); tile search 99.6 / 99.2. Small open models read coloured marks poorly, as the set-of-mark paper warns.

HR-Bench 4K (800 questions, 8B): greedy native 76.0; one-shot box + crop 79.8; tile search + crop 78.5. Zooming helps single-object questions (87.2 to 94.0) but not cross-object ones (about 65 for every method). **Zoom-select** (keep the most confident of the native answer, the one-shot crop answer and the one-shot zoom-video answer, with a confidence gate that skips the search when the native answer is confident) reaches **81.8** (held-out half 82.5) while searching 40% of questions; published best with Qwen3-VL-8B: 80.4 (LazyMCoT).

Trajectory (oracle box, 16 frames): pausing on each target matters most (8B two-object questions 88.9 with no pause, 98.1 with a 2-frame pause on a tour); path shape matters less.

`prep_bench.py` extracts benchmark images, `bench.py` loads any benchmark in one format, `jobs/pipe.sh` runs localization then answering.

## Files

- `render.py`: camera tools. Zoom / tour paths (constant zoom ratio, eased pan, crops always from the original), `final_view` (the crop a zoom ends on), `snake` (native-resolution snake scan).
- `vstar_zoom.py`: runs all arms for one model. `--src gt` (oracle boxes), `pred` (model's one-shot box), `snake1,snake2` (box-free scan), `file --boxes_file x.json` (boxes from `refine_loc.py`).
- `refine_loc.py`: box localization strategies (one-shot, iterative refinement, stack/tree with verification, tile-seeded search); saves `boxes/<model>/<strategy>.json` with boxes, every search step, calls, prompt tokens and localization metrics (dev / held-out).
- `boxes/`: localization outputs of every strategy and model. `results/*_loc.jsonl`, `*_traj.jsonl`: answers with those boxes.
- `make_report.py` + `report_template.html`: build `report/` from `results/`.
- `results/<model>.jsonl`: one row per (question, arm, box source) with the reply, letter, correctness, prompt tokens, boxes. `*_snake.jsonl`: snake-scan runs. `*_summary.txt`: tables with paired McNemar tests.

## Reproduce

Paths are set at the top of each script (`RAW` = V* folder with `test_questions.jsonl` and the per-image box JSONs from `craigwu/vstar_bench`, `HERE` = output folder). On the DTU node: `source /work3/monka/TTAugV2/.venv/bin/activate` (vLLM 0.34, transformers 5.22).

```
CUDA_VISIBLE_DEVICES=0 python vstar_zoom.py --model Qwen/Qwen3-VL-8B-Instruct --src gt,pred --arms img,img4,crop,img+crop,vid,img+vid,img+keys
CUDA_VISIBLE_DEVICES=0 python vstar_zoom.py --model Qwen/Qwen3-VL-8B-Instruct --src snake1,snake2 --suffix _snake --arms img,img4,img+crop,vid,img+vid,img+keys
CUDA_VISIBLE_DEVICES=0 python refine_loc.py --model Qwen/Qwen3-VL-8B-Instruct --strategies one@1m,one@4m,ref@4m:0.5:3,tiles@1m:0.5:2:2
B=boxes/Qwen3-VL-8B-Instruct
CUDA_VISIBLE_DEVICES=0 python vstar_zoom.py --model Qwen/Qwen3-VL-8B-Instruct --src one4m,tiles --boxes_file one4m=$B/one_4m.json,tiles=$B/tiles_1m_0.5_2_2.json --suffix _loc --arms img,img+crop,img+vid,img+traj
python make_report.py --main Qwen3-VL-8B-Instruct
```
