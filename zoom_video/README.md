# Zoom video vs zoomed-in image on V* (Qwen3-VL 2B / 4B / 8B)

Does showing a VLM a code-rendered video of an image (every pixel real) beat showing it images? First tests on V*Bench (191 questions), Qwen3-VL Instruct in vLLM, one greedy pass, answer constrained to the option letters.

Plan for the whole idea (tool catalog, director interface, experiment matrix, research questions, reading list): `plan/index.html` (claude.ai artifact: https://claude.ai/artifact/ETZpqWcoEdkBcXK6gxVgBK).

Report with all numbers, paired tests and worked examples (input, box, camera path, crop, playable videos, every model's answer): open `report/index.html` in a browser (also published as a claude.ai artifact, visible inside the DTU organization: https://claude.ai/artifact/ATZTFguS3wJPc6zpegcHWt).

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

## Closed-loop camera exploration (`explore.py`)

Instead of finding a box first and zooming once, a camera explores the photo step by step and the answer is read from the full image plus the video of its path. Two controllers, run on the same questions in one process (`--modes opt,vla`):

- **`opt`, confidence optimiser.** Each step proposes candidate next views (zoom into the centre or a quadrant, pan, zoom out, boxes the model grounded for the question), scores every candidate by the answer distribution of the video extended with it, and moves to the best `confidence + beta * novelty` (confidence = 1 - normalised entropy over the option letters; novelty = share of the view not yet seen at that zoom). It stops when the top option reaches `--stop` (after `--min_steps` moves) or after `--steps` moves.
- **`vla`, the model moves the camera.** Each step the model sees the full image, the video so far and the current view, and replies with JSON `{notes, todo, action: move | zoom_out | answer, frame: full | current, x1, y1, x2, y2}` (constrained decoding). `notes` and `todo` are fed back as its memory and agenda; a box in the `current` frame zooms recursively.

Outputs per benchmark: `<model>_<bench>_explore.jsonl` (full trace per question and mode: views, letter probabilities, scores, the model's notes), `..._explore_summary.txt` (accuracy against the plain image on the same questions, questions fixed / broken, moves, whether a view covered the annotated target, calls and prompt tokens per question) and `..._explore_rows.jsonl` for `score_treebench.py`. `jobs/explore.sh` runs V* then TreeBench as one LSF job.

Confidence is not correctness: check the `fixed` / `broke` columns and the accuracy-after-k-moves line before trusting the optimiser's gains.

## Answer, point, many tours, combine (`multizoom.py`)

A variant of answer-point-zoom (`apz.py` on `zoom-video-vstar`). The pointing call asks for up to `--k` regions (default 6). Each question then gets several different zoom tours, one call each: the original tour of the first two regions (`base`), the same in reverse order (`rev`), with less or more context around the regions (`tight`, `wide`), one longer tour through the first four regions (`all`) and tours pairing the third region with the first two (`pairXY`); at most `--tours` (default 8), and 3 for questions with one region. The final answer is the option with the highest probability averaged over the tours. The run also answers from the photo alone and saves every tour's probabilities, so the summary compares the average with the single base tour (paired McNemar), each tour alone, the average over the first n tours, subsets (base + reverse, the three margins) and other combinations (product, most confident tour, vote). `--regions_alone 1` adds the first variant (one zoom per region, averaged), which on V* scored 90.1 against 95.3 for the base tour: single-region zooms lose relative-position questions. `jobs/multizoom.sh` runs V* then TreeBench as one LSF job (files tagged `_tours`).

## Reasoning with visual primitives (`sketch.py`)

For TreeBench's reasoning questions. A planning call gives a sketch as JSON, `{"shapes": [{"type": box | circle | point | line | arrow, x1, y1, x2, y2, label}]}` in drawing order (at most `--shapes`, default 6; constrained decoding; it may give none). Code draws the shapes on the photo one by one, numbered and coloured. The answer is then read from: the photo alone (`base`), the photo + the JSON as text (`json`), the photo + a video that adds one shape per step (`video`), the photo + the same steps as separate images (`frames`, same pixels and tokens as the video), the photo + the finished sketch as one image (`final`), and the video + JSON. The summary gives accuracy per arm with paired McNemar tests against the photo alone and against the video, accuracy on the questions that got a sketch, shape counts and types, and the per-category table. The finished sketches of the first questions are saved to `<out>/sketches/`. `jobs/sketch.sh` runs it on TreeBench as one LSF job.

`prep_mc.py` converts two further benchmarks to the same folder layout for `sketch.py`: CV-Bench (`nyu-visionx/CV-Bench`, 2,638 questions: 2D Count, 2D Relation, 3D Depth, 3D Distance) and four single-image BLINK tasks (val split, 509 questions: Relative Depth, Spatial Relation, Object Localization, Counting). `jobs/sketch_mc.sh` runs the sketch experiment on both (photo at 1 MP, since these images are small). CV-Bench's 3D images and BLINK's depth and localization images already have boxes or points drawn in them by the benchmark.
