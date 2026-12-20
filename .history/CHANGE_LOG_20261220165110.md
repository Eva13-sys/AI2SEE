# Changelog

## Stage 1 - baseline
- Added `main.py` with `index`, `search` and `sheet` commands.
- Fixed model name to `ViT-B-32-quickgelu` (OpenAI weights need QuickGELU; open_clip warned of a mismatch).
- Video discovery now recurses and accepts mp4/mov/avi/mkv, and exits with a clear error if none are found.
- Added `probe.py` to test query variants for the Q05 failure analysis.