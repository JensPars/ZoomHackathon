# ZoomBench confirmation, written 2026-12-16 before any model was run on it
Model: Qwen3-VL-8B-Instruct (4B as a replication). All multiple-choice questions, one constrained letter, greedy decoding. No setting is tuned on this data.
Baseline: the best of the plain photo at 4 MP (native), up to 16 MP (native cap), and enlarged to 16 MP.
Primary: tile search (tiles@1m:0.5:2:2) + full photo + zoom video, minus the baseline. It was the best V* method (98.4) and did not help on HR-Bench 4K.
Secondary: zoom-select = the most confident of native photo, one-shot crop, one-shot video (one@4m), minus the baseline. It was the best HR-Bench method.
A method counts as confirmed only if the 95% bootstrap interval of its gain is above 0. Both results are reported either way.

## Amendment, 2026-12-16 03:56, while the 8B run was still localizing (no ZoomBench answer existed)
New primary, "search-and-check": the more confident of (a) the plain photo enlarged to 16 MP and (b) tile search + full photo + zoom video. Minus the baseline above.
Chosen offline from 10 combinations on V* (96.3, +3.7 [+0.5, +7.3]) and HR-Bench 4K (80.4, +2.8 [+0.1, +5.4]), because it was above the plain baseline on both with only two answers.
The earlier primary and secondary are still reported.
Caveat, added at the same time: the HR-Bench 4K figure above used the photo capped at 16 MP without enlarging. With the enlarged photo, as in this rule, HR-Bench 4K is 79.1, +2.1 [-0.2, +4.8] over the enlarged photo and +1.6 [-1.2, +4.5] over the capped one, so not significant there.
