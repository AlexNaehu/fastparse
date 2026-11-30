# Icon captioner: notes for each teammate, and disclaimers

Owner: Alex. Status as of 2026-11-30. Branch `alex/icon-captioner`.

This file says what the icon captioner work needs from each of you, what it changes for your
part, and how far its numbers can be trusted. Results and tables are in
[`icon_captioner_report.md`](icon_captioner_report.md); how to run everything is in
[`experiments/icon_captioner/README.md`](../experiments/icon_captioner/README.md).

What changed since the first version of these notes (2026-11-29): the icon models were retrained
without the OS-Atlas Linux screenshots and with 11,431 web screenshots added, and everything was
re-measured. The team's `main` (labelled test split, icon task in the shared eval, OCR split) was
merged into the branch. The numbers below are from the rerun.

## What exists

Eleven pipelines can be compared with `fastparse-eval`. Only the captioner differs between them;
detector, OCR and merge are the baseline's.

| Pipeline | Captioner |
|-|-|
| `omniparser_v2` | unchanged baseline |
| `florence2_none`, `florence2_none_int8` | original weights, image path in ONNX Runtime (FP32 captions identical to the baseline) |
| `florence2_light`, `_medium`, `_heavy`, each also with `_int8` | pruned and fine-tuned Florence-2 |
| `icon_classifier` (INT8), `icon_classifier_fp32` | image classifier over 389 labels plus `other` |

## Ayman (OCR, evaluation, official runs)

1. **Official numbers.** Everything in the report was measured on my laptop (Apple M5 Pro), not on
   the reference machines, and five of the eight retrained pipelines were timed while the laptop
   was busy (report, section 5b). Please run the ten new pipelines with the usual command on the
   M2 Pro and on the GPU node, for example
   `fastparse-eval --pipeline icon_classifier --device cpu --split dev --tasks speed`.
   The weights are described under "Weights" below.
2. **The overlap with the test set is resolved. No action needed from you.** 26 of the 150 test
   screenshots (every `osatlas_*` file) were pixel-identical to OS-Atlas Linux screenshots in my
   first training data. All OS-Atlas Linux screenshots are now held out (split `held_out`, used for
   nothing) and every model was retrained. A rerun of the pixel check finds the same 26 copies, all
   `held_out`; the list is still in `results/icon_captioner/team_test_overlap.json`. The test
   sources Aria-UI and GUI-360 were never in my data. Hunter and Landon: if your detector training
   used OS-Atlas, check your own data against that list.
3. **Icon labels now exist (reviewed drafts, not hand-drawn gold, in SPEC's words), and they do not
   match my label list.** The 150 test screenshots are labelled on `main`. The icon task runs for all my pipelines:
   `fastparse-eval --pipeline <p> --device cpu --split test --tasks icons --label-map data/icon_labels/label_map.json`.
   Only the prediction side goes through the map, and the labelled names are accessible names from
   the applications ("close window" where my list has `close`, "thunderbird mail"), so every
   pipeline scores low (the baseline 7.3%, `florence2_light` 7.5%, `florence2_medium` 7.0%,
   `florence2_heavy` 7.4%, `icon_classifier` 5.8%; files in
   `results/icon_captioner/official_icons/`, my laptop, not an official run). Request to you and
   Regan: map the labelled names onto the label list too (a second map applied to the label side,
   or labels written with names from `data/icon_labels/labels.json`); otherwise near-synonyms
   count as errors for every pipeline. I ran
   `python scripts/make_tables.py compare --split test results/**/*.json`: it printed the baseline
   0.073, `florence2_light` 0.075, `florence2_medium` 0.070, `florence2_heavy` 0.074 and
   `icon_classifier` 0.058 in the "Icon acc." column (sizes 1,223, 1,096, 796, 679 and 143 MB,
   total over the three stages) and `--` for the other columns of those rows, because the speed
   runs are on the dev split. The baseline and the three pruned levels are within 0.4 points of
   each other and the classifier is 1.2 to 1.6 points lower.
4. **A request for the shared eval.** An "agreement with a reference pipeline" task would make the
   comparison with the original Florence-2 official. Today it lives in
   `experiments/icon_captioner/eval_agreement.py`. I did not touch `fastparse/eval/`.
5. **Your Phase 1 guess about the captioner does not hold.** The report expected the decoding loop
   to dominate and the vision encoder to be cheap at 64x64. Measured: the vision tower is 80.9% of
   the time, the decoder layers 9.6% (`results/icon_captioner/florence_profile_cpu.json`).
6. **OCR is now the limit.** With `icon_classifier` the caption stage is 10.4 ms per screen and OCR
   is about 93% of the total on my laptop (a noisy run; OCR is the noisiest stage). Any further CPU
   speedup has to come from OCR.
7. **If OCR changes, my inputs change.** Icon boxes reach the captioner after the OCR merge. A
   different text finder changes which boxes are treated as icons, so agreement should be
   rechecked on the final OCR. I have not combined my work with the new OCR split.
8. **Shared files I edited:** `requirements.txt` (adds `onnx`, `onnxruntime`,
   `sentence-transformers`, `scikit-learn` and `pyarrow<20`), the bottom of `fastparse/pipeline.py` (ten
   registrations), `fastparse/paths.py` (`TEAM_WEIGHTS_REV` pinned to my weights upload),
   `.gitignore`, and the repo map in the top-level `README.md`. The baseline
   component and `fastparse/eval/` are unchanged. The branch contains a merge of `main` as of
   2026-11-29 21:14 (b4f560e); that merge left `fastparse/pipeline.py` and the baseline
   component as they were.
9. **The baseline crashes on a screenshot that has icon boxes but no OCR text.**
   `remove_overlap_new` in `fastparse/components/omniparser_v2.py` (a verbatim upstream copy)
   appends a bare box list instead of a dict when `ocr_bbox` is empty, and `Pipeline.parse`
   (`fastparse/pipeline.py`, the sort on `e["content"]`) then raises `TypeError`. Every pipeline is
   affected, since they share the baseline merge step. It hit 7 of the 11,431 web screenshots I
   added; none of the 150 test screenshots triggers it. I did not change the baseline file; it
   needs your decision.

## Hunter and Landon (detector: pruning and distillation)

1. **The classifier and the pruned Florence-2 models were trained on boxes from the baseline
   YOLO11-m.** A pruned or distilled detector produces slightly different boxes (tighter, looser,
   shifted, or more small ones), and the crops change with them. Please tell me when a detector
   is final so I can rerun agreement on its boxes; retraining takes about 12 minutes of training for
   the classifier (129,419 train icons, 15 epochs, 2,640 icons per second in
   `results/icon_captioner/training/classifier_efficientnet_lite0_metrics.json`), plus the
   INT8 export.
2. **Nothing in my code depends on the detector class.** I only use the icon boxes the pipeline
   passes to `Captioner.caption`. If Landon adds a `text` class to the student, the captioner
   should keep receiving icon boxes only.
3. **Crop size is fixed at 64x64**, the same crop the baseline captioner uses. Very small elements
   are upscaled to 64x64 before captioning, as in the baseline.
4. **Landon: ScreenParse is sorted by host.** Its parquet files are sorted by site name, so the
   first 10,000 rows your notebook streams are sites whose names start with digits or early
   letters. I took twelve files spread over the alphabet instead (`experiments/icon_captioner/README.md`
   lists them). My list of the test sites, `experiments/icon_captioner/team_test_sites.txt`
   (words matched against the host of each page), can be reused to keep test sites out of
   detector training; none of the test sites occurred in the pages I took.

## Regan (integration)

1. **Pipeline names** to compose with other parts: `icon_classifier` is the fast path. The
   captioner classes are `IconClassifierCaptioner` (`fastparse/components/icon_classifier.py`) and
   `CompressedFlorence2Captioner` (`fastparse/components/florence2_compressed.py`); both implement
   `Captioner` and `model_files()`.
2. **The `caption` field changes meaning with the classifier.** It is one of 389 short label
   strings or the literal string `other` (31.2% of icons on my own test split and 45.1% on the
   150 team test screenshots, `agreement_icon_classifier.json` and
   `agreement_team_test_icon_classifier.json`), not a free sentence. Anything downstream that
   shows or matches captions should expect that. The Florence-2 variants still return sentences.
   The labelled names in your test labels are accessible names, not my labels; see Ayman item 3.
3. **Device behaviour.** `icon_classifier` uses the INT8 model on CPU and MPS and the FP32 model on
   CUDA. On CUDA it needs `onnxruntime-gpu`; without it the pipeline raises an error and does not
   fall back to the CPU silently. The compressed Florence-2 runs its image path in ONNX Runtime
   on the CPU and runs everything in FP16 PyTorch on CUDA.
4. **Threads.** ONNX Runtime sessions follow `torch.get_num_threads()`, so `--threads` in
   `fastparse-eval` controls my stage too.

## Weights

Weights are not in git. They are in the team Hugging Face repo (`TEAM_WEIGHTS_REPO` in
`fastparse/paths.py`) under the folder `icon_captioner/`, 50 files, 7.7 GB, and `TEAM_WEIGHTS_REV`
in this branch is pinned to that upload: revision `de93e1e8` (full:
`de93e1e8641781294d5e7c979cf5e00421a9cd60`).

```bash
python scripts/fetch_weights.py icon_captioner              # everything, 7.7 GB
python scripts/fetch_weights.py icon_captioner/classifier   # only the classifier, 19.8 MB
```

- `icon_captioner/classifier/`: the installed classifier (`model_int8.onnx`, `model_fp32.onnx`, `labels.json`).
- `icon_captioner/florence2/<level>/`: `none`, `light`, `medium`, `heavy`, each with the FP32 and
  INT8 runtime files and the PyTorch weights used on CUDA.
- `icon_captioner/classifier_runs/`: the three training runs behind the classifier comparison
  (`efficientnet_lite0`, `mobilenetv2_100`, `resnet50`).

The pin points at the retrained upload of 2026-11-30, which also contains the 150 test
screenshots. Whoever uploads next should move the pin forward, not back.

## Disclaimers about this research

Please read these before quoting any number from my part.

1. **Teacher agreement, not accuracy.** "Label agreement" means the model gave the same label as
   the original Florence-2. If the original is wrong, a model that copies the mistake scores as
   correct. No human checked the captions. The one number scored against labels is the official
   icon task (Ayman item 3), and it is low for every pipeline, the baseline included.
2. **The label list is partly hand-edited.** Clusters come from an embedding model plus an
   overrides file I reviewed by hand (114 cluster edits, 45 of them drops to `other`, and 29
   caption pins; reviewed again after the web data arrived). Another person would draw some
   boundaries differently, and several labels are near-synonyms (`next` and `forward`, `rectangle`
   and `square`). One label is named after a degenerate teacher caption
   (`add new project project project`).
3. **About a quarter of icons are `other`.** Part of that is deliberate (junk captions from the
   teacher are dropped), part is rare captions. The teacher's `other` rate is 27.3% on my test
   split and 30.4% on the team test; the classifier says `other` 31.2% and 45.1% of the time. An
   agent gets no information from `other`.
4. **The models are 9 to 14 points worse on screenshots unlike their training data.** On the 124
   clean team test screenshots (never in my data), label agreement with the teacher is 73.8% for
   `florence2_light`, 64.4% for `florence2_heavy` and 65.2% for `icon_classifier`, against 77.7 to
   83.0% on my own held-out split; on all 150 screenshots it is 70.5%, 59.3% and 58.9%
   (`results/icon_captioner/agreement_team_test_*.json`). On the 11 dev screenshots (521 icons)
   the trained models lose 8 to 13 points against my split. Heavier pruning generalizes worse.
   Adding 11,431 web screenshots to the training data did not measurably raise these numbers
   (first models against retrained models on the same 124 screenshots: -1.1 to +1.9 points; on web
   no consistent sign), so more web data is not the fix I expected. The retrained numbers for the
   124 are derived from the all-150 and OS-Atlas files (report, section 7b). The headline numbers
   on my own split are an upper bound.
5. **Timings come from one shared laptop, partly measured while it was busy.** Run-to-run noise
   is about 10%. Five of the eight retrained pipelines were timed with the unchanged detector stage
   slower than normal (304 to 315 ms against 272 to 286 ms), so their caption times are probably a
   few percent too slow; they are marked in the report. Ratios should carry over to the reference
   machines better than absolute milliseconds; neither is official until rerun there.
6. **INT8 on Florence-2 is not a speed result.** It halves the file size at almost no agreement
   cost after fine-tuning, but it is not reliably faster on an ARM CPU (faster per screen, by 12%
   at `none` and 4 to 7% at the pruned levels where it is inside the noise, and slower at batch
   128).
7. **CUDA paths were never run.** The code exists and is unit tested on CPU only.
8. **Fine-tuning was short.** Five epochs on 100,000 icons
   (`results/icon_captioner/training/florence2_<level>_finetune.json`); validation exact match
   moved by 0.1 to 0.5 points in the last epoch, so longer training might close a little of the
   gap to the original, not much.
9. **The plan changed from the proposal.** The proposal aimed pruning at the text decoder. After
   profiling, pruning was aimed at the vision tower, because that is where the time is.
10. **Data and model licences.** The training icons come from five public datasets (OS-Atlas
    macOS screenshots, ServiceNow/ui-vision, macpaw-research/Screen2AX-Tree, Writer/omniact, and
    ScreenParse, CC-BY-4.0) and the teacher is OmniParser's fine-tuned Florence-2. OS-Atlas Linux
    screenshots were indexed but are held out and not used for anything. Each source has its own
    licence. The derived weights are for this course project; check those licences before any
    other use. The datasets themselves are not in the repo or in the weights repo.
11. **The test set is not blind with respect to one design decision.** I added web data because
    the test set is 63 percent web and because the first models did 11 to 19 points worse on it
    than on my own split. No test image or test caption was trained on, and ScreenParse pages of the
    59 test sites were filtered out by host name (none occurred). But the decision about what to add
    was informed by the test set. The numbers did not rise after the change, so I see no sign it
    inflated them, but treat the team-test numbers as not fully blind.
12. **The label list changed between the two versions of the results.** The retrained models use
    389 labels plus `other` (the first models used 342 plus `other`), so before and after numbers
    are not against the same labels.
13. **How this was produced.** The code, experiments and report were written with heavy use of an
    AI coding assistant (Claude Code) under my direction. Tests and an independent automated
    review passed, but treat it like any unreviewed teammate code until someone on the team
    has read it.
