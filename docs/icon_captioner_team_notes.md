# Icon captioner: notes for each teammate, and disclaimers

Owner: Alex. Status as of 2026-11-29. Branch `alex/icon-captioner`.

This file says what the icon captioner work needs from each of you, what it changes for your
part, and how far its numbers can be trusted. Results and tables are in
[`icon_captioner_report.md`](icon_captioner_report.md); how to run everything is in
[`experiments/icon_captioner/README.md`](../experiments/icon_captioner/README.md).

## What exists

Eleven pipelines can be compared with `fastparse-eval`. Only the captioner differs between them;
detector, OCR and merge are the baseline's.

| Pipeline | Captioner |
|-|-|
| `omniparser_v2` | unchanged baseline |
| `florence2_none`, `florence2_none_int8` | original weights, image path in ONNX Runtime (FP32 captions identical to the baseline) |
| `florence2_light`, `_medium`, `_heavy`, each also with `_int8` | pruned and fine-tuned Florence-2 |
| `icon_classifier` (INT8), `icon_classifier_fp32` | image classifier over 342 labels plus `other` |

## Ayman (OCR, evaluation, official runs)

1. **Official numbers.** Everything in the report was measured on my laptop (Apple M5 Pro), not on
   the reference machines. Please run the ten new pipelines with the usual command on the M2 Pro
   and on the GPU node, for example
   `fastparse-eval --pipeline icon_classifier --device cpu --split dev --tasks speed`.
   The weights are described under "Weights" below.
2. **26 of the 150 test screenshots are in my training data. This needs a decision from you.**
   Every `osatlas_*` file in the test set you uploaded on 2026-11-29 is pixel-identical to an
   OS-Atlas screenshot in my icon dataset: 20 are in my train split, 5 in val, 1 in test. The
   list is in `results/icon_captioner/team_test_overlap.json`. My models score 89 to 94% on those
   26 and 63 to 75% on the other 124, so icon numbers that include them are inflated. The
   options: (a) you replace those 26 with screenshots from a source I did not train on, or
   (b) I retrain the classifier and the three Florence-2 levels without them (about 2 hours on
   my laptop) and re-upload. Until one of these happens, please score my part on the 124 only.
   The other test sources (the web screenshots, `ariaui_*`, `gui360_*`) have no copy in my data.
   Hunter and Landon: if your detector training used OS-Atlas, the same check applies to you.
3. **There are no gold icon labels yet.** When I measured, the repo had 11 unlabelled dev
   screenshots and no train, val or test split, so every accuracy number I report is agreement
   with the original Florence-2, not accuracy against a human label. The test screenshots have
   no labels on `main` yet. For the test set, icon labels need to come from
   my label list (`data/icon_labels/labels.json`), or be mapped onto it with
   `data/icon_labels/label_map.json`, otherwise the shared icon accuracy task cannot score the
   classifier: it returns label strings such as `close`, not sentences.
4. **A request for the shared eval.** An "agreement with a reference pipeline" task would make the
   comparison with the original Florence-2 official. Today it lives in
   `experiments/icon_captioner/eval_agreement.py`. I did not touch `fastparse/eval/`.
5. **Your Phase 1 guess about the captioner does not hold.** The report expected the decoding loop
   to dominate and the vision encoder to be cheap at 64x64. Measured: the vision tower is 80.9% of
   the time, the decoder layers 9.6% (`results/icon_captioner/florence_profile_cpu.json`).
6. **OCR is now the limit.** With `icon_classifier` the caption stage is 9.3 ms per screen and OCR
   is about 93% of the total on my laptop. Any further CPU speedup has to come from OCR.
7. **If OCR changes, my inputs change.** Icon boxes reach the captioner after the OCR merge. A
   different text finder changes which boxes are treated as icons, so agreement should be
   rechecked on the final OCR.
8. **Shared files I edited:** `requirements.txt` (adds `onnx`, `onnxruntime`,
   `sentence-transformers`, `scikit-learn` and `pyarrow<20`), the bottom of `fastparse/pipeline.py` (ten
   registrations), `fastparse/paths.py` (`TEAM_WEIGHTS_REV` pinned to my weights upload),
   `.gitignore`, and the repo map in the top-level `README.md`. The baseline
   component and `fastparse/eval/` are unchanged.

## Hunter and Landon (detector: pruning and distillation)

1. **The classifier and the pruned Florence-2 models were trained on boxes from the baseline
   YOLO11-m.** A pruned or distilled detector produces slightly different boxes (tighter, looser,
   shifted, or more small ones), and the crops change with them. Please tell me when a detector
   is final so I can rerun agreement on its boxes; retraining takes about 20 minutes for the
   classifier.
2. **Nothing in my code depends on the detector class.** I only use the icon boxes the pipeline
   passes to `Captioner.caption`. If Landon adds a `text` class to the student, the captioner
   should keep receiving icon boxes only.
3. **Crop size is fixed at 64x64**, the same crop the baseline captioner uses. Very small elements
   are upscaled to 64x64 before captioning, as in the baseline.

## Regan (integration)

1. **Pipeline names** to compose with other parts: `icon_classifier` is the fast path. The
   captioner classes are `IconClassifierCaptioner` (`fastparse/components/icon_classifier.py`) and
   `CompressedFlorence2Captioner` (`fastparse/components/florence2_compressed.py`); both implement
   `Captioner` and `model_files()`.
2. **The `caption` field changes meaning with the classifier.** It is one of 342 short label
   strings or the literal string `other` (28.0% of test icons), not a free sentence. Anything
   downstream that shows or matches captions should expect that. The Florence-2 variants still
   return sentences.
3. **Device behaviour.** `icon_classifier` uses the INT8 model on CPU and MPS and the FP32 model on
   CUDA. On CUDA it needs `onnxruntime-gpu`; without it the pipeline raises an error and does not
   fall back to the CPU silently. The compressed Florence-2 runs its image path in ONNX Runtime
   on the CPU and runs everything in FP16 PyTorch on CUDA.
4. **Threads.** ONNX Runtime sessions follow `torch.get_num_threads()`, so `--threads` in
   `fastparse-eval` controls my stage too.

## Weights

Weights are not in git. They are in the team Hugging Face repo (`TEAM_WEIGHTS_REPO` in
`fastparse/paths.py`) under the folder `icon_captioner/`, 50 files, 7.7 GB, and `TEAM_WEIGHTS_REV`
in this branch is pinned to that upload (`94fcb98e`).

```bash
python scripts/fetch_weights.py icon_captioner              # everything, 7.7 GB
python scripts/fetch_weights.py icon_captioner/classifier   # only the classifier, 19 MB
```

- `icon_captioner/classifier/`: the installed classifier (`model_int8.onnx`, `model_fp32.onnx`, `labels.json`).
- `icon_captioner/florence2/<level>/`: `none`, `light`, `medium`, `heavy`, each with the FP32 and
  INT8 runtime files and the PyTorch weights used on CUDA.
- `icon_captioner/classifier_runs/`: the three training runs behind the classifier comparison
  (`efficientnet_lite0`, `mobilenetv2_100`, `resnet50`).

The pin points at the newest commit of the weights repo as of 2026-11-29, which also contains the
150 test screenshots. Whoever uploads next should move the pin forward, not back.

## Disclaimers about this research

Please read these before quoting any number from my part.

1. **Teacher agreement, not accuracy.** "Label agreement" means the model gave the same label as
   the original Florence-2. If the original is wrong, a model that copies the mistake scores as
   correct. No human checked the captions.
2. **The label list is partly hand-edited.** Clusters come from an embedding model plus an
   overrides file I reviewed by hand (85 cluster edits, 20 caption pins). Another person would draw
   some boundaries differently, and several labels are near-synonyms (`next` and `forward`,
   `rectangle` and `square`).
3. **About a quarter of icons are `other`.** Part of that is deliberate (junk captions from the
   teacher are dropped), part is rare captions. An agent gets no information from `other`.
4. **The models are 11 to 19 points worse on screenshots unlike their training data.** Training
   data is public desktop screenshots, mostly macOS and Linux, with very few Windows, web or
   mobile screens. On the 11 dev screenshots (521 icons) every trained model loses about 15 points
   of label agreement, and on the 124 clean team test screenshots (2,535 icons) 11 to 19 points:
   `florence2_light` 74.9%, `florence2_heavy` 64.0%, `icon_classifier` 63.3%, against 81 to 86% on
   my own held-out split. The headline numbers in the report are from my own split, so read them
   as an upper bound. Heavier pruning generalizes worse. Domain shift is the likely cause; more
   varied training data (web, Windows) is the fix and has not been tried.
5. **Timings come from one shared laptop.** Run-to-run noise is about 10%. Speed runs were kept
   only when the unchanged detector stage showed its normal time. Ratios should carry over to the
   reference machines better than absolute milliseconds; neither is official until rerun there.
6. **INT8 on Florence-2 is not a speed result.** It halves the file size at almost no agreement
   cost after fine-tuning, but it is not reliably faster on an ARM CPU (slightly faster per
   screen, inside the noise, and slower at batch 128).
7. **CUDA paths were never run.** The code exists and is unit tested on CPU only.
8. **Fine-tuning was short.** Five epochs on 100,000 icons; validation was still rising slightly
   for `light` and `heavy`. Longer training might close part of the gap to the original.
9. **The plan changed from the proposal.** The proposal aimed pruning at the text decoder. After
   profiling, pruning was aimed at the vision tower, because that is where the time is.
10. **Data and model licences.** The training icons come from four public datasets (OS-Atlas,
    ServiceNow/ui-vision, macpaw-research/Screen2AX-Tree, Writer/omniact) and the teacher is
    OmniParser's fine-tuned Florence-2. Each has its own licence. The derived weights are for this
    course project; check those licences before any other use. The datasets themselves are not
    in the repo or in the weights repo.
11. **How this was produced.** The code, experiments and report were written with heavy use of an
    AI coding assistant (Claude Code) under my direction. Tests and an independent automated
    review passed, but treat it like any unreviewed teammate code until someone on the team
    has read it.
