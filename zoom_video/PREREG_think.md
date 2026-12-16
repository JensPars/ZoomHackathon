# Point and Film, version 2: think when there are several places (written 2026-12-16 15:45)

Found on saved HR-Bench 4K answers: for questions where the model points at two or more places, a short reasoning on the photo beats the direct film
answer (+2.6 [+0.2, +5.2] overall with 4 reasonings). At the time of writing only 16 of 200 HR-Bench and 16 of 191 V* questions of the new runs were read.

Rule, fixed: the model points. One place -> direct answer from photo + film (as before). Two or more places -> average (log scores) of three answers:
the direct answer from photo + film, the answer after a short reasoning on the photo, the answer after a short reasoning on photo + film (both greedy, <= 256 tokens).
If it points nowhere, the places come from the object names, and the same rule applies.
- Primary: version 2 minus version 1 (same run, arm A), pooled over V*, ZoomBench, HR-Bench 4K (questions pooled, HR repeats grouped). Success = 95% interval above 0.
- Fresh data: the same difference on HR-Bench 8K and on MME-RealWorld (stricter scoring), neither used to find the rule.
- Reference on HR-Bench 4K: a colleague's plan-score-loop, 83.1.
Analysis: route.py, variant "A + both", column "only for several places".
