# Prediction from the compute study (written 2026-12-16 14:40, before any result)

On V* (8B) the size of the photo used for POINTING decided the accuracy (0.5 / 1 / 2 / 4 MP: 74.3 / 76.4 / 85.3 / 93.2), while the number and size
of the film frames hardly mattered beyond 4 to 8 frames (8 frames of 0.0625 / 0.25 / 1 MP: 91.6 / 93.2 / 95.3).
Prediction: spending more on pointing (16 MP instead of 4 MP) raises accuracy with the same film, and pointing at 16 MP with tiny frames
(0.0625 MP) beats reading the plain 16 MP photo, at about the same number of tokens.
- Test A: film 16,0,8,0.25 minus film 4,0,8,0.25, pooled over V*, ZoomBench, HR-Bench 4K (8B). Success = 95% interval above 0.
- Test B: film 16,0,8,0.0625 minus photo@16, same pooling.
V* photos are only about 3.4 MP, so there the gain can only come from enlarging; HR-Bench 4K and ZoomBench are the informative ones.
Run: scale.py --point 4,8,16 --rounds 0 --frames 8 --photo 16 --suffix _point
