# Final test on MME-RealWorld-Lite, written 2026-12-16 11:04, before any of its answers existed
Why: the main method was developed on ZoomBench, V* and HR-Bench, so those scores are optimistic. No model answer on MME-RealWorld-Lite has been looked at.
Data: all 1,919 multiple-choice questions (benchdata/mmerw). Model: Qwen3-VL-8B-Instruct; 4B as a replication. Greedy decoding, one constrained letter, no setting tuned here.
Method, fixed: answer, point, zoom = jobs/ask.sh, source "ask", arm "img4+vid" (photo at up to 4 MP, 1 MP frames, at most 8 frames, at most 4x enlargement, at most 2 regions).
Test 1 (primary): method minus the best of the plain photo at up to 4 MP, at up to 16 MP, and enlarged to 16 MP.
Test 2: method minus Zoom-Refine with a 4 MP first stage (baselines.py, zoomrefine4).
Test 3: the same regions as a tour minus as plain close-ups (arm "img4+crop").
Passed only if the 95% bootstrap interval lies above 0. Questions about the same photo are resampled together. All three results are reported either way.
