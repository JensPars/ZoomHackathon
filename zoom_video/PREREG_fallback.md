# Fallback test on MME-RealWorld (written 2026-12-16, before any answer of this run)

Found on HR-Bench 4K (saved answers): when the model returns no region for the whole question, asking it only for the object names and
their boxes (one@4m) and filming those gives +1.9 [+0.5, +3.8] over filming the middle of the photo.

Test: MME-RealWorld-Lite, 8B, the 531 questions (of 1,919) where the first reply had no usable region. Same answering settings as the main run
(arm img4+vid, 1 MP frames, 8 frames, max_up 4, 2 regions). The other 1,388 answers stay as they are.
- Primary: fallback minus original over all 1,919 questions (bootstrap over photos); success = the 95% interval is above 0.
- Secondary: fallback minus Zoom-Refine4 over all 1,919 questions.
The three tests in PREREG_mmerw.md keep using the ORIGINAL method; this is reported as a separate, later version.
Analysis: analyze_fallback.py
