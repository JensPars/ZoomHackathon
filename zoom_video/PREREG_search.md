# "When it cannot find it, search harder" (written 2026-12-16 14:55, before any answer of this run)

MME-RealWorld-Lite, 8B. After the fallback step the model still answers "(E) not in the image" on 304 of 1,919 questions (right on 41).
Only for those: tile search (tiles@1m:0.5:2:2, the same setting as on V*), then the film of what it finds, same answering settings (img4+vid).
"(E)" stays available as an answer. This data has been looked at, so the result is development evidence; the final claim needs questions of the full
MME-RealWorld that are not in the Lite set.
- Primary: search step minus no search step, all 1,919 questions, photos resampled. Success = 95% interval above 0.
- Control: the search step must also beat simply forbidding "(E)" (best other option from the saved scores) on the same 304 questions.
Analysis: analyze_search.py
