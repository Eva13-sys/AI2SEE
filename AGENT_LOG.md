# Agent log

1. **Instruction:** "Build a CLIP frame index and search CLI per START_HERE.md."
   **Check:** ran index/search/sheet; the run failed because the index step never completed.
   **Decision:** found an open_clip QuickGELU warning and fixed the model name to `ViT-B-32-quickgelu`; made video discovery robust.
2. **Instruction:** "Explain the failing result."
   **Check:** viewed the contact sheet (Q05 showed the bus) and ran `probe.py` with query variants.
   **Decision:** kept the baseline unchanged; documented Q05 as a temporal-reasoning limit for a later stage.