# FastParse

A low-latency screen parser (MIT 6.5940 TinyML final project). A screen parser turns a screenshot into a
list of UI elements (boxes, text, icon descriptions). The starting point is Microsoft's OmniParser V2,
re-implemented here with per-stage timing and checked to give identical output. Each part of the project
makes one stage faster and is measured with the same evaluation script.

Where the time goes on CPU (Phase 1, `docs/phase1_report.md`): OCR is about 70% (almost all of it the
CRAFT text finder), the icon captioner about 20%, the detector about 3%.

- **`docs/SPEC.md`**: baseline definition, output format, component interfaces, evaluation protocol, test data.
- **`docs/phase1_report.md`**: Phase 1 results (setup, profiling, findings).

## Quick start

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt -e .
.venv/bin/python -m playwright install chromium   # only for tools/capture_web.py and its test
.venv/bin/python scripts/setup_third_party.py     # pinned OmniParser + V2 weights (~1.1 GB)
.venv/bin/python scripts/fetch_weights.py         # team checkpoints from Hugging Face (needs access)
.venv/bin/python scripts/fetch_weights.py --screens # test-split screenshots into data/screens/ (needs access)
.venv/bin/fastparse-eval --pipeline omniparser_v2 --split dev --limit 2 --repeats 1
.venv/bin/python -m pytest -q tests
```

## Repo map

```
fastparse/                 the package; everything the eval runs lives here
  schema.py                shared output format (Element, ParseResult)
  timing.py                StageTimer, per-stage timing
  pipeline.py              Pipeline (detector + OCR + captioner + merge) and the registry of named pipelines
  paths.py                 repo paths and pinned model revisions
  components/base.py       Detector / OCR / Captioner interfaces
  components/omniparser_v2.py   baseline components (YOLO11-m, EasyOCR, PaddleOCR, Florence-2)
  components/icon_classifier.py      icon captioner: batched INT8 label classifier (ONNX Runtime)
  components/florence2_compressed.py  icon captioner: pruned, quantized Florence-2
  components/ocr/          OCR split into text finder + text reader: base.py (interfaces, registry, SplitOCR),
                           finders.py, readers.py, easyocr_lines.py (crops/tensors/decoding shared by readers)
  components/              new components go here, one file each
  icon_labels.py           fixed icon label list: clustering of Florence-2 captions
  eval/run.py              fastparse-eval CLI
  eval/ocr_bench.py        fastparse-ocr-bench: OCR-only timing + accuracy, finder and reader scored separately
  eval/metrics.py          mAP, small-element recall, OCR CER, icon accuracy, model size
  eval/data.py             data/manifest.json loader
scripts/                   reusable tools
  setup_third_party.py     fetch pinned OmniParser repo + V2 weights
  fetch_weights.py         fetch team checkpoints from the shared Hugging Face repo
  gpu_profile.sh           full setup + GPU speed profile on a Linux CUDA machine
  check_detector.py        what a detector checkpoint really is (classes, arch, GFLOPs)
  import_omniparser_samples.py  adds OmniParser's sample screenshots as the dev split
  import_desktop_datasets.py    adds Linux/Windows test screenshots from public datasets (OS-Atlas, Aria-UI, GUI-360)
  set_complexity.py        fills in each screenshot's complexity bucket from the baseline's element count
  make_tables.py           results JSON -> LaTeX tables
experiments/               training notebooks and one-off studies; not imported by fastparse
  phase1/                  the studies behind docs/phase1_report.md
  distill/                 distilled detector: Colab notebook, how to share its weights
  icon_captioner/          icon captioner: dataset, label list, classifier, pruned Florence-2 (see its README)
tools/                     data collection: screenshots + draft labels, interaction recordings
  capture.py               macOS window + accessibility-tree labels
  capture_web.py           web page in headless Chromium + DOM labels (dom_labels.js); page lists in data/web_pages*.tsv
  draw_labels.py           label boxes over a screenshot, for checking by eye
  view_parses.py           HTML viewer: true labels vs. every pipeline stage (OCR, detector, merge, errors)
  apply_label_fixes.py     applies review fixes (data/labels/review.json) to draft labels
tests/                     pytest (test_icon_*.py, test_classifier_export.py, test_florence2_compressed.py: icon captioner)
data/                      manifest.json, screens/, labels/, sequences/, icon_labels/ (label list and its overrides)
results/                   one JSON per eval run
third_party/OmniParser     pinned upstream clone (not in git)
weights/                   all model weights (not in git)
```

## How the pipeline fits together

`Pipeline.parse(image)` in `fastparse/pipeline.py` runs OCR and the detector on the screenshot, merges
their boxes with OmniParser's overlap rule, then sends the boxes that still need a description to the
captioner. Each stage is a component that implements one interface from `fastparse/components/base.py`:

| Interface | Method | Returns |
|---|---|---|
| `Detector` | `detect(image, timer, conf=None)` | `Detections` (boxes, scores, labels) |
| `OCR` | `read(image, timer, boxes=None)` | `list[TextItem]` |
| `Captioner` | `caption(image, boxes, timer)` | `list[str]`, one per box |

Images are RGB `uint8` NumPy arrays of shape (H, W, 3). Boxes are normalized `[x1, y1, x2, y2]` in [0, 1].
Every component also has `model_files()`, so the eval can report model size.

Timing: each method gets a `StageTimer`. Wrap your work in `with timer.stage("detector"):` (or `"ocr"`,
`"caption"`), and add sub-stages with dotted names such as `"ocr.det"`. The eval reports every stage name it
sees, with no other changes needed.

## Adding your work

1. **Write a component.** Make a new file in `fastparse/components/` that implements the interface for your
   stage, including `model_files()`. To swap in a different detector you may not need code at all:
   `YoloDetector(weights, imgsz=...)` in `components/omniparser_v2.py` loads any Ultralytics `.pt` file or
   exported folder (ONNX, OpenVINO).
2. **Register a pipeline.** At the bottom of `fastparse/pipeline.py`, add a function decorated with
   `@register("your_name")` that builds a `Pipeline` from your component and the baseline's other two.
   Change one stage at a time, so the comparison with `omniparser_v2` isolates your change.
   `distilled_yolo` at the bottom of that file is a working example.
3. **Training code** goes in `experiments/<topic>/` (notebooks are fine), with a short README.
4. **Weights** go in the shared Hugging Face repo, not in git (see below).
5. **Evaluate** with `fastparse-eval --pipeline your_name` (next section).

## Running the evaluation

```bash
fastparse-eval --pipeline omniparser_v2 --device cpu --split test                 # everything
fastparse-eval --pipeline your_name     --device cpu --split test --tasks speed,detector
fastparse-eval --pipeline your_name     --split dev --tasks speed --limit 3       # quick check
```

`--tasks` is any of `speed` (ms per stage), `detector` (mAP, small-element recall), `ocr` (character
error rate) and `icons` (label accuracy). Each run writes `results/<pipeline>_<device>_<time>.json`.
`python scripts/make_tables.py compare --split test results/**/*.json` turns runs into the report's LaTeX
tables.

GPU: `bash scripts/gpu_profile.sh <pipeline> [split]` sets everything up on a Linux CUDA machine and runs
the speed profile. Jobs on the Compute Balancer run from a pushed commit, so push before you submit.

**Report numbers from `fastparse-eval` only.** It uses the same screenshots, warm-up, repeats and CUDA
syncing for everyone. Numbers from a training notebook aren't comparable.

## Looking at results: the parse viewer

```bash
python -m fastparse.eval.run --pipeline omniparser_v2 --split test --tasks ocr --save-parses
python tools/view_parses.py --parses results/<run>/parses     # writes results/<run>/viewer.html
python tools/view_parses.py --split test                      # labels only: results/label_viewer.html
```

Open the HTML file in a browser. The page is organized by pipeline part, each judged against the true
labels it should match. Tabs (keys 1–5) focus one part; the side panel has one group per part, and every
sub-layer can be switched on or off:

| Part | Shows | Compared with |
|---|---|---|
| Detector (YOLO) | matched boxes, boxes matching no label, interactables it missed | labeled interactables, IoU ≥ 0.5 |
| OCR, before the merge | text read right / misread / missed, OCR boxes on no labeled text | labeled text (eval's rule on OCR output) |
| Florence-2 | captioned boxes, with the label under each | labels under the box |
| Merge → final output | text kept, text moved onto detector boxes, dropped detector boxes and why, text lost in the merge | labeled text (the eval's own CER and recall) |

"Lost in merge" is text OCR read but the eval counts as missed, because the merge moved it onto a detector
box whose center is outside the label. Hover lists every visible box under the pointer; the item list shows
the focused part's problems first (click to locate). Sort screenshots by worst CER, worst detector recall,
or most text lost in merge. `--parses` can be repeated to combine runs.

## OCR work: text finder vs text reader

OCR is two models: a **finder** (CRAFT, ~70% of CPU time) that locates text lines and a **reader** (EasyOCR's
CRNN) that reads each line. `fastparse/components/ocr/` splits them so each can be swapped alone
(finders in `finders.py`, readers in `readers.py`; the old import name `ocr_parts` still works):
add a class with `@register_finder("name")` (`find(image) -> pixel quads`) or `@register_reader("name")`
(`read(image, quads) -> TextItems`). Constructor options go after a colon on the command line, e.g.
`craft:canvas_size=1280` or `craft:weights=weights/craft/pruned50.pth`.

`fastparse-ocr-bench` runs only OCR on the labeled test split, with the same timing protocol as the eval:

```bash
fastparse-ocr-bench --finder craft                       # finder work: time + accuracy of a finder
fastparse-ocr-bench --finder craft:canvas_size=1280      #   read with the baseline reader for end-to-end CER
fastparse-ocr-bench --boxes cache --reader easyocr:qnnpack=True   # reader work: read cached CRAFT boxes (no CRAFT cost)
fastparse-ocr-bench --boxes gt    --reader easyocr:qnnpack=True   #   or the labels' own boxes (no finder errors at all)
```

| Score | What it measures |
|---|---|
| finder `text_recall` | labeled text elements with a found box center inside |
| finder `on_text_precision` | found boxes whose center is in a labeled text element (a lower bound: labels miss some minor text) |
| finder `ref_recall/precision@0.5` | agreement with the baseline CRAFT boxes; shows how far a pruned or quantized finder drifts |
| reader `CER` | character error rate as in fastparse-eval; with `--boxes gt`, each labeled box against its own reading |

Finder boxes are cached in `results/ocr_cache/<finder spec>/` (git-ignored). The first run computes the
CRAFT reference boxes once (~10 s per screenshot). The cache is keyed by spec string, so pass
`--refresh-cache` after changing weights behind the same spec. Results go to `results/ocr_bench/`.
Final numbers still come from the full pipeline: `fastparse-eval --pipeline omniparser_v2 --finder X --reader Y`.
`SplitOCR(craft, easyocr)` gives output identical to the baseline (`experiments/ocr/check_split_equivalence.py`).

### Faster text readers

`experiments/ocr/profile_reader.py` shows where the baseline reader's time goes. On the test split, the
BiLSTM is 60% and the CNN 34%. EasyOCR also reads **one line at a time on CPU**: its `batch_size` is
ignored, and each line gets its own DataLoader.

| Reader spec | What it is |
|---|---|
| `easyocr` | the baseline reader |
| `easyocr_fast` | same weights and preprocessing; lines grouped by padded width and read in batches (`batch_size=8`). Identical text to `easyocr` |
| `easyocr_onnx:model=fp32` | `easyocr_fast`'s loop with the network in ONNX Runtime |
| `easyocr_onnx:model=both_int8` (default) | ONNX, static INT8 convs (per-channel, calibrated on dev lines) + dynamic INT8 LSTM. 3.9 MB vs 15 MB |
| `easyocr_onnx:model=p50_r5_both_int8` | 50% structured-pruned + distilled reader, same INT8. 1.0 MB |

`easyocr_onnx` needs only its `.onnx` file (the character set and decoder come from EasyOCR's config, not
its PyTorch weights). A reader that keeps EasyOCR's crops and decoding but swaps the network subclasses
`BatchedEasyOCRReader` (`readers.py`) and returns the network from `_network()`.

Registered pipelines with only the reader changed (detector, captioner, merge and CRAFT as `omniparser_v2`):
`ocr_reader_fast`, `ocr_reader_int8`, `ocr_reader_p50_int8`, e.g.
`fastparse-eval --pipeline ocr_reader_p50_int8 --split dev`. Any reader also works ad hoc with
`fastparse-eval --pipeline omniparser_v2 --reader <spec>`.

The team's readers (`both_int8`, `p50_r5_both_int8`, `p50_r5_fp32` and the `p50_r5` checkpoint) are on
Hugging Face: `python scripts/fetch_weights.py ocr/reader` puts them in `weights/ocr/reader/` (git-ignored).
To make them yourself:

```bash
python experiments/ocr/export_reader_onnx.py      # FP32 export; checks it against PyTorch
python experiments/ocr/quantize_reader_onnx.py --method percentile   # INT8 variants (dyn, conv, both); calibrated on dev
python experiments/ocr/quantize_reader_onnx.py --method percentile --sensitivity   # per-conv sensitivity
```

**Pruned readers.** `experiments/ocr/train_reader.py` prunes whole channels and LSTM units, keeping
the largest-norm ones (`--width 128` keeps 50% of every layer). It then fine-tunes the smaller reader with
CTC loss plus distillation from the baseline reader. Training lines come from
`experiments/ocr/build_line_dataset.py`: rendered synthetic UI text, plus OS-Atlas Linux screenshots of
apps outside the test split, labeled by the baseline reader. Dev lines are used only for validation.
After training, export the student and make its INT8 version, then read it as
`easyocr_onnx:model=<name>_both_int8`:

```bash
python experiments/ocr/build_line_dataset.py synth --n 60000 && python experiments/ocr/build_line_dataset.py desktop
python experiments/ocr/train_reader.py --width 128 --name p50_r5 --desktop-repeat 5 --kd 2 --epochs 12
python experiments/ocr/export_reader_onnx.py --weights weights/ocr/reader/english_g2_p50_r5.pth
python experiments/ocr/quantize_reader_onnx.py --fp32 weights/ocr/reader/english_g2_p50_r5_fp32.onnx --method percentile --variants both
```

Test split, cached CRAFT boxes, compared with the baseline reader's output (not the true labels). Times
are the reader's median per screenshot on the M2 CPU:

| Reader | ms | Speedup | CER vs baseline | Size |
|---|---|---|---|---|
| `easyocr` (baseline) | 687 | 1.00× | 0.001 | 15.1 MB |
| `easyocr_fast` | 527 | 1.31× | 0.001 | 15.1 MB |
| `easyocr_onnx:model=both_int8` | 178 | 3.86× | 0.008 | 3.9 MB |
| `easyocr_onnx:model=p50_r5_both_int8` | 81 | 8.47× | 0.035 | 1.0 MB |

Some of the pruned reader's disagreement with the baseline is it fixing the baseline's own mistakes
(e.g. "3.53 PM" → "3:53 PM"), so CER against the baseline is not accuracy.

Compare readers on cached CRAFT boxes against the baseline's output:
`fastparse-ocr-bench --split test --labels baseline --boxes cache --reader easyocr_onnx`.

## Sharing weights (Hugging Face)

Team checkpoints live in one private Hugging Face model repo, one folder per model (e.g.
`distill/yolo11s_640/`). The repo id and the pinned revision are `TEAM_WEIGHTS_REPO` and `TEAM_WEIGHTS_REV`
in `fastparse/paths.py`.

```bash
huggingface-cli login                                                  # once; or set HF_TOKEN
python scripts/fetch_weights.py                                         # download everything into weights/
python scripts/fetch_weights.py distill                                 # just one folder
huggingface-cli upload <TEAM_WEIGHTS_REPO> <local file or dir> <folder>/<name>   # share a checkpoint
```

After an upload, set `TEAM_WEIGHTS_REV` to the commit hash it prints, so everyone evaluates the same file.
Never commit a token.

## Working in the repo

- Work on a branch and open a pull request into `main`.
- Don't commit weights, screenshots outside the dev split, saved parses, or `.env` files; `.gitignore`
  covers them.
- Keep the baseline (`omniparser_v2` and `components/omniparser_v2.py`) unchanged. It's what every result
  is compared against.
- Run `pytest -q tests` before pushing.
