# FastParse

A low-latency screen parser (MIT 6.5940 TinyML final project). Starting point:
Microsoft's OmniParser V2, re-implemented with per-stage timing and verified
to give identical output.

- **`docs/SPEC.md`**: baseline definition, output format, component
  interfaces, evaluation protocol, test data. Start here.
- **`docs/phase1_report.md`**: Phase 1 results (setup, profiling, findings).

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python scripts/setup_third_party.py     # pinned OmniParser + V2 weights (~1.1 GB)
.venv/bin/fastparse-eval --pipeline omniparser_v2 --split dev --limit 2 --repeats 1
.venv/bin/python -m pytest -q tests
```

## Layout

```
fastparse/
  schema.py            shared output format (Element, ParseResult)
  timing.py            StageTimer, per-stage timing
  pipeline.py          Pipeline (detector + OCR + captioner + merge) and the registry
  components/base.py   Detector / OCR / Captioner interfaces
  components/omniparser_v2.py   baseline components (YOLO11-m, EasyOCR, PaddleOCR, Florence-2)
  eval/run.py          fastparse-eval CLI
  eval/metrics.py      mAP, small-element recall, OCR CER, icon accuracy, model size
  eval/data.py         data/manifest.json loader
scripts/
  setup_third_party.py         fetch pinned OmniParser repo + V2 weights
  gpu_profile.sh               full setup + GPU speed profile on a Linux CUDA machine
  check_detector.py            what a detector checkpoint really is (classes, arch, GFLOPs)
  check_baseline_equivalence.py   our baseline vs upstream OmniParser, element by element
  compare_caption_resize.py    upstream's CPU 768 px crop upsampling vs 64 px
  ocr_batch_sweep.py           PaddleOCR recognition batch size vs speed and memory
  import_omniparser_samples.py adds OmniParser's sample screenshots as the dev split
  make_tables.py               results JSON -> LaTeX tables
tools/
  capture.py           screenshot + accessibility-tree draft labels (macOS)
  record_sequence.py   frames + input events for incremental parsing (macOS)
tests/                 metric sanity tests (pytest)
data/                  manifest.json, screens/, labels/, sequences/
results/               one JSON per eval run
third_party/OmniParser pinned upstream clone
weights/               OmniParser V2 weights (not in git)
```
