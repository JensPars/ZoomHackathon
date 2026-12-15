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
- Work in progress (`refine_loc.py`): closing the gap between predicted and oracle boxes. Localizing at native resolution instead of 1 MP lifts "target inside the zoom view" from 88 to 96% (8B); iterative zoom-in refinement and a candidate stack with yes/no verification are being tested.

## Files

- `render.py`: camera tools. Zoom / tour paths (constant zoom ratio, eased pan, crops always from the original), `final_view` (the crop a zoom ends on), `snake` (native-resolution snake scan).
- `vstar_zoom.py`: runs all arms for one model. `--src gt` (oracle boxes), `pred` (model's one-shot box), `snake1,snake2` (box-free scan), `file --boxes_file x.json` (boxes from `refine_loc.py`).
- `refine_loc.py`: box localization strategies (one-shot, iterative refinement, stack/tree with verification, tile-seeded search); saves boxes and localization metrics.
- `make_report.py` + `report_template.html`: build `report/` from `results/`.
- `results/<model>.jsonl`: one row per (question, arm, box source) with the reply, letter, correctness, prompt tokens, boxes. `*_snake.jsonl`: snake-scan runs. `*_summary.txt`: tables with paired McNemar tests.

## Reproduce

Paths are set at the top of each script (`RAW` = V* folder with `test_questions.jsonl` and the per-image box JSONs from `craigwu/vstar_bench`, `HERE` = output folder). On the DTU node: `source /work3/monka/TTAugV2/.venv/bin/activate` (vLLM 0.34, transformers 5.22).

```
CUDA_VISIBLE_DEVICES=0 python vstar_zoom.py --model Qwen/Qwen3-VL-8B-Instruct --src gt,pred --arms img,img4,crop,img+crop,vid,img+vid,img+keys
CUDA_VISIBLE_DEVICES=0 python vstar_zoom.py --model Qwen/Qwen3-VL-8B-Instruct --src snake1,snake2 --suffix _snake --arms img,img4,img+crop,vid,img+vid,img+keys
CUDA_VISIBLE_DEVICES=0 python refine_loc.py --model Qwen/Qwen3-VL-8B-Instruct --strategies one@1m,one@4m,ref@4m:0.5:3
python make_report.py --main Qwen3-VL-8B-Instruct
```
