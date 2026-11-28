# Phase 1 studies

One-off investigations behind `docs/phase1_report.md`. Run them from the repo root.

- `check_baseline_equivalence.py`: our timed baseline vs. upstream OmniParser, element by element.
- `compare_caption_resize.py`: upstream's CPU 768 px crop upsampling vs. 64 px crops for Florence-2.
- `ocr_batch_sweep.py`: PaddleOCR recognition batch size vs. speed and memory.
