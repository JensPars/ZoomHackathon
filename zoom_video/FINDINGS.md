# All findings (16 December 2026, 17:00)

Model: Qwen3-VL-8B unless stated. Scores are % right. Brackets are 95% bootstrap ranges; "n.s." = the range includes 0. HR-Bench repeats each question 4 times, so it has 200 independent questions. Commands: `REPRODUCE.md`, `jobs/history.txt`.

## 1. The method and its scores

**Point and Film** (`pf.py`, `route.py`, page `onepage/index.html`): the model points at what it needs to see, code films that place (8 frames, whole photo to close-up), the model answers from photo + film. Points nowhere: ask only for the object. Points at several places: also think twice and average three answers. No training.

| | V* (191) | ZoomBench (620) | HR-Bench 4K (200) | HR-Bench 8K (200) | MME-RealWorld-Lite (1,919), normal / stricter |
|---|---|---|---|---|---|
| Photo, normal size (up to 4 MP) | 84.3 | 49.5 | 76.0 | 70.4 | 49.1 / 58.3 |
| Sharpest photo (up to 16 MP) | 92.7 | 55.8 | 77.5 | 74.4 | 53.0 / **60.4** |
| ZoomEye (our re-implementation) | 85.3 | 53.5 | 75.4 | not run | not run |
| Zoom-Refine (our re-implementation) | 86.9 | 63.9 | 77.8 | 73.5 | 49.8 / 57.2 |
| Tile search + film (ours, slower) | **98.4** | 62.6 | 77.1 | 77.4 | not run |
| LazyMCoT (published) | 91.1 | | 80.4 | 77.4 | |
| Plan, score, loop (Marco, reported, better of two rules) | 95.3 | 60.8 | 83.1 | not run | not run |
| **Point and Film** | 94.8 | **66.8** | **85.4** | **83.5** | **55.1** / 59.7 |

Over the first four benchmarks (1,211 questions): +5.6 [+3.8, +7.5] over Zoom-Refine, +8.8 [+6.6, +11.0] over the sharpest photo, +3.9 [+2.0, +5.9] over tile search + film. Over all five, with the stricter scoring (3,130 questions): +3.7 [+2.5, +5.0] over Zoom-Refine, +3.0 [+1.7, +4.3] over the sharpest photo.

## 2. What we can claim

1. **A film beats one image at the same cost.** About 1,000 visual tokens each, 1,011 questions: film minus the same views tiled in one image +5.8 [+3.9, +7.9] (significant on all three benchmarks); film minus whole photo +20.5 [+17.5, +23.5]. The test was fixed before the results. Tiling mixes up left and right: on V* position questions 66 (tiled) against 91 (film).
2. **The model knows where to look but cannot see it.** V*: photo 84.3, random spot erased 82.7, the spot it points at erased 39.3, only the film of that spot 93.7. Repeats on ZoomBench (49.5 / 49.8 / 32.6 / 67.6), HR-Bench 4K (76.0 / 75.9 / 40.9 / 79.9), V* with 4B (81.7 / 82.2 / 42.4 / 91.6) and 2B (76.4 / 77.0 / 41.4 / 88.5).
3. **Finding the place costs tokens, looking at it is cheap** (V*, film only). Photo used for pointing 0.5 / 1 / 2 / 4 MP: 74 / 76 / 85 / 93. Frames 2 / 4 / 8 / 16: 62 / 90 / 93 / 94. Frame size 0.06 / 0.25 / 1 MP: 92 / 93 / 95. Extra pointing rounds 0 / 1 / 2: 93 / 89 / 91. At about 8,000 tokens the film leads the photo by 4.2 [+0.5, +7.9]; below 4,000 they are equal. Hard questions gain (80 to 88), easy ones do not (96 to 98).
4. **Think only when there are several places.** Rule written before the full runs: HR-Bench 4K +3.1 [+0.9, +5.6], HR-Bench 8K (not used to find it) +3.8 [+1.1, +6.6], V* +1.6 [0, +3.7], ZoomBench +0.3 n.s., MME-RealWorld +1.3 [+0.3, +2.3] (stricter scoring +0.9 [-0.1, +1.9]). Always thinking about the plain photo, without film: V* 88.5, ZoomBench 43.9, HR-Bench 4K 79.5.
5. **When the model gives up, ask a simpler question.** It points nowhere on 1% (ZoomBench) to 28% (MME-RealWorld) of questions. Asking only for the object: HR-Bench 4K +1.9 [+0.4, +3.8], HR-Bench 8K +2.1 [+0.4, +4.2], MME-RealWorld +2.8 [+1.9, +3.7] (+0.8 with stricter scoring).
6. **Film against still close-ups** of the same places: +1.1 [+0.2, +1.9] over 2,930 questions; the film uses more tokens there.

## 3. What we must not claim

- **Not "video beats images".** The same frames as separate images do as well (-0.1 [-0.8, +0.5]), and so does one good close-up at equal tokens (-1.1 [-3.0, +0.8]). In Qwen3-VL a held frame and an image give bit-identical features (`feat_check.py`). No video advantage over labelled images in Qwen3-VL, Qwen2.5-VL or InternVL3.5 either.
- **Not best on V*.** Tile search + film 98.4 (it was developed on V*), Marco 95.3.
- **MME-RealWorld is a tie with the sharpest photo, not a win.** Every question offers "not in the image", right for only 51 of 1,919, but picked 531 times with the photo and 522 by Zoom-Refine. With normal scoring the final method leads the sharpest photo by +2.1 [+0.5, +3.8] and Zoom-Refine by +5.4 [+3.7, +7.0]. Forbidding that answer for everyone (added after seeing results): +2.5 [+0.9, +4.1] over Zoom-Refine, +1.4 [-0.1, +2.9] over the normal photo, **-0.7 [-2.3, +1.0] against the sharpest photo**. The planned test 1 (beat the best plain photo) was set for the version without the thinking step and did not pass: +1.6 [-0.1, +3.2].
- **The photo-only baseline must include the photo enlarged to 16 MP.** Our early V* gains were measured against a weaker one.
- **TreeBench:** no significant gain, even with the true regions. Film cannot fix wrong pointing, and it visits at most two places.

## 4. Video encoders that really link frames

- **VideoChat3-4B**, V* with true regions: smooth film 95.8, shuffled frames 92.1; linking adds +4.2 [+1.0, +7.3]. Still pictures with the same tokens: 95.3 (tie). All frames as stills: 99.0 at 2.2 times the tokens.
- **LLaVA-OneVision-2** mixes frames only through its codec path: +3.2 over the strict control on two-picture questions, but two pictures shown twice tie it.
- **LLaVA-OneVision-2 against HiVES** (published 96.3 / 80.4 / 77.6 on V* / 4K / 8K): tile search + film 97.9 on V*, one-shot regions 80.9 on 4K and 75.5 on 8K. About even.
- A clear win for a video encoder at equal tokens is still missing.

## 5. Counting

- PixMo-Count: numbered count video 79.2, best plain photo 66.8. CountQA: 44.8 against 28.9. It fails above about 20 objects (19.3).
- Drawing the numbers instead of listing the boxes as text: 8B +8.1, 4B +2.6, 2B -6.3.
- One prompt that lets the model choose zoom or count: chooses correctly almost always; PixMo-Count 74.5, ZoomBench 69.0 (film only).

## 6. Search methods tried

- **Tile search** (yes/no on every tile, then refine): best on V* (98.4), not elsewhere; 5.0 s and 39,000 tokens against 2.1 s and 11,500 for Point and Film.
- **Asking once** finds the place on 96.3% of V* targets; search by time inside a video 97.6% with 7.3 calls: not worth it.
- Binary / hierarchical search, coloured candidate boxes, attention maps: worked but did not beat asking once or tile search.
- Choosing places from the whole question instead of from object names: +4.5 on ZoomBench. This is where most of the early gain came from.

## 7. Tried, no gain

- **Merging several films** (ThinkMerge style, 8 films): HR-Bench 4K 81.2, +2.0 n.s. over one film at 4 times the tokens; V* 93.2 against 92.1. ThinkMerge on the plain photo: 80.0.
- **Merging other answers of the same model:** -0.6 to +0.5 when the rule is chosen on other benchmarks (`combine.py`).
- **Skipping the film when the photo answer is sure:** loses accuracy on V* and ZoomBench; the model is often sure and wrong (`gate.py`).
- **Most confident of photo / crop / video:** helps (HR-Bench 4K 81.8) but through selection, not through video.
- Free resolution from shifted frames, subtracting the erased-photo answer, looking elsewhere after erasing, three sampled camera paths, tiled counting, a leaner two-call version.

## 8. Speed (one H100, V* photos, one question at a time)

Zoom-Refine 0.9 s, ZoomEye 1.1 s, **Point and Film 2.1 s**, sharpest photo 3.3 s, tile search + film 5.0 s. The simpler question adds about 1 s when needed. The thinking step is not timed. Film alone in the last step is as accurate as photo + film (+0.2 n.s.) with about 45% fewer tokens in that step.

## 9. Unfinished, partial numbers only

- ~~Thinking step on MME-RealWorld~~: finished, see the table and section 2, point 4.
- **16 MP photo for pointing and answering** (`sharp.py`), finished on all three: final method HR-Bench 4K 85.0 (-0.4 [-2.2, +1.5]), V* 96.9 (+2.1 [-1.0, +5.2]), ZoomBench 68.5 (+1.8 [-0.5, +4.0]). Higher on two of three, none significant, and it costs more tokens. The early +10 on ZoomBench was only its first questions.
- **Model size (32B):** weights are on disk, never run to the end.

## 10. Next steps, most useful first

1. Test the 16 MP first look on new questions: it looks a little better on small photos (V*, ZoomBench), but that is not proven.
2. Combine tile search with the thinking rule, or use it only when pointing fails: V* shows the room (98.4 against 94.8).
3. Let the film visit more than two places (the failure example on the page).
4. Use the enlarged photo when the photo is small: it is as good as our method on MME-RealWorld.
5. Compare with plan, score, loop question by question (needs Marco's saved answers).
6. Run the final method on a second model and time the thinking step.
7. Find a task where a frame-linking video encoder beats still pictures at equal tokens.

### Ideas for other tasks (not tested, except counting)

Code-rendered films first; world models only when the answer is not in the photo (another viewpoint, what happens next).

- **Spatial questions:** the model lists the objects and their places (a small scene graph), code draws a simple map and moves through it. Controls: the same list as plain text, and the enlarged photo. Hint from counting: drawing beat text by 8 points with the 8B model, but lost with the 2B model.
- **Dark or faint details:** change contrast or brightness from frame to frame. Control: one photo whose contrast is already improved.
- **Charts:** move from bar to bar. **Long documents:** read line by line. **Maps and wires:** follow one line.

## Method notes

- Rules written before results: `PREREG_zoombench`, `PREREG_mmerw`, `PREREG_fallback`, `PREREG_search`, `PREREG_point`, `PREREG_think` (.md). The stricter MME-RealWorld scoring was added afterwards.
- V*, ZoomBench and HR-Bench 4K were used while developing. HR-Bench 8K was used only for earlier methods.
- Related work to cite: LazyMCoT, Zoom-Refine, ZoomEye, HiVES (2612.09681), ActiveScope (2606.24292; 4B: V* 96.3, 4K 78.1, 8K 74.8), VisLens (2608.30705), ThinkMerge (2512.02874), Snell et al. (2408.03314), Show Don't Tell (2607.21072), SandboxVLM (2511.10946), Give the Model a Finger (2610.27756), LLaVA-OneVision-2 (2605.25979), VideoChat3 (2607.14935).
