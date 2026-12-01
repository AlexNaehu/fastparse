# Icon captioner

Makes the icon-captioning stage (about 20% of the baseline's CPU time on the M2 Pro in Phase 1; stage timings
are in the report) faster. Two approaches, both compared against the original captioner, the baseline's
fine-tuned Florence-2 (it is the teacher of my models; I write "the original captioner" below): (1) a
structurally pruned, fine-tuned and quantized Florence-2 as an intermediate baseline, (2) a small image
classifier distilled from the original captioner that picks a label from a fixed list (plus `other`) and runs
on all icons of a screenshot in one batch, INT8.
Results and analysis: [`docs/icon_captioner_report.md`](../../docs/icon_captioner_report.md).
Everything here is run from the repo root with the repo's `.venv`.

Words used here, as in the report: the **baseline** is `omniparser_v2`, Phase 1's configuration with 64 px icon
crops (`resize_crops=False`). **Label agreement** (`eval_agreement.py`) is a model giving the same label as the
original captioner; it is the same kind of measure as Hunter's detector "fidelity" and the OCR bench's
"agreement with the baseline", a comparison with the baseline's output, not with true labels. **Label
accuracy** is the shared eval's `label_accuracy` against the test labels (the true labels). The agreement
numbers come from `eval_agreement.py`, not from `fastparse-eval` (the top-level `README.md` asks for
`fastparse-eval` numbers, but the shared eval has no agreement task; the team notes request one).

## Pipelines it registers

All use the baseline detector, OCR and merge from `omniparser_v2`; only the captioner changes
(registered at the bottom of `fastparse/pipeline.py`).

| Name | Captioner |
|---|---|
| `florence2_<level>` | Pruned Florence-2, FP32. `<level>` is `none`, `light`, `medium` or `heavy` (definitions in `LEVELS`, `fastparse/components/florence2_compressed.py`). `none` is unpruned. |
| `florence2_<level>_int8` | Same, with INT8 (ONNX Runtime image path, dynamic INT8 language model). |
| `icon_classifier` | Classifier, INT8 ONNX on CPU (FP32 on CUDA). |
| `icon_classifier_fp32` | Classifier, FP32 ONNX. |

On CPU and MPS the Florence-2 image path runs in ONNX Runtime and the language side in PyTorch on CPU.
On CUDA the `_int8` Florence-2 pipelines run the same FP16 PyTorch model as the non-INT8 ones (INT8 is CPU
only), and the classifier needs the GPU build of ONNX Runtime (`onnxruntime-gpu`); without it the classifier
raises an error instead of silently running on the CPU. The ONNX Runtime sessions use as many threads as
PyTorch (`torch.get_num_threads()`), so `fastparse-eval --threads N` governs them too.

## Run order

Steps 1 to 3 build the data and label list; 4 to 6 train, export and install the classifier; 7 builds the
Florence-2 levels; 8 measures. Times are approximate, on an Apple M5 Pro.

| # | What | Command | Reads | Writes | Time |
|---|---|---|---|---|---|
| 1 | Fetch public screenshots | `.venv/bin/python -I experiments/icon_captioner/fetch_screens.py` | Hugging Face datasets (OS-Atlas, UI-Vision, Screen2AX-Tree, OmniACT, ScreenParse; pinned commits) | `data/screens/public/` and `index.jsonl` | about 10.6 GB download |
| 2 | Build icon dataset | `.venv/bin/python -I experiments/icon_captioner/build_icon_dataset.py --index data/screens/public/index.jsonl --out data/icons` | `index.jsonl`, runs the `omniparser_v2` pipeline | `data/icons/crops.npy`, `meta.jsonl`, `parts/`, `failed.jsonl` | about 1.5 to 2.5 h on MPS |
| 3 | Build label list | `.venv/bin/python -I experiments/icon_captioner/build_labels.py --icons data/icons --out data/icon_labels` | `data/icons/meta.jsonl`, `data/icon_labels/overrides.json` | `data/icon_labels/label_map.json`, `labels.json`, `results/icon_captioner/label_stats.json` | minutes |
| 4 | Train classifier (once per arch) | `.venv/bin/python -I experiments/icon_captioner/train_classifier.py --arch efficientnet_lite0 --out weights/icon_captioner/classifier_runs/efficientnet_lite0` | `data/icons`, `data/icon_labels` | `model.pt`, `labels.json`, `metrics.json` in `--out` | about 9 to 26 min each (12 min for `efficientnet_lite0`) |
| 5 | Export to ONNX FP32 and INT8 | `.venv/bin/python -I experiments/icon_captioner/export_classifier.py --run weights/icon_captioner/classifier_runs/efficientnet_lite0` | `<run>/model.pt`, `data/icons`, `data/icon_labels` | `model_fp32.onnx`, `model_int8.onnx`, `quant_check.json` in the run folder | minutes |
| 6 | Install the chosen run | copy `model_fp32.onnx`, `model_int8.onnx`, `labels.json` from the chosen run into `weights/icon_captioner/classifier/` | | | seconds |
| 7 | Prune, fine-tune, export one Florence-2 level | `.venv/bin/python -I experiments/icon_captioner/prune_florence.py --level medium --device mps` | `data/icons` | files listed below | about 28 to 47 min of training per level |
| 8 | Agreement with Florence-2 | see "Measuring" | | `results/icon_captioner/agreement_*.json` | minutes |

Repeat step 7 for `none`, `light`, `medium`, `heavy`. `--epochs` defaults to 5 (what the committed levels were
trained with); level `none` is never trained, only exported. `--out` defaults to
`weights/icon_captioner/florence2/<level>/`, where the pipelines look.

Options worth knowing (all have defaults, see `--help`): `build_icon_dataset.py` takes `--device`, `--limit`,
`--part-size` and resumes from `data/icons/parts/` if interrupted; `build_labels.py` takes
`--min-caption-count`, `--distance-threshold`, `--min-label-count`, `--max-labels`; `train_classifier.py`
takes `--epochs` (default 15), `--icons`, `--labels`, `--device`; `prune_florence.py` takes `--epochs`, `--out`, `--icons`, `--device`.
`fetch_screens.py` takes `--out` and `--datasets`.

`screenparse` is the web source: `docling-project/screenparse` at revision `bc0113f94e262ac39bf881c60547a09b5b4e4462`,
twelve of its 1,448 files only: `train/000000.parquet` to `000002`, then every 160th up to `001440` (the files are
sorted by site name; about 7.7 GB, CC-BY-4.0). Screenshots of sites listed in
`team_test_sites.txt` (words matched against the labels of the URL host) are skipped, so the models never train on the
team's test sites. `--datasets screenparse` adds its rows to `index.jsonl` and leaves the rows of the other datasets as they are.

The OS-Atlas Linux screenshots (267 screenshots, 18,443 icons, ids starting with `os_atlas/linux_`) are held out of
everything: the team's frozen test set samples OS-Atlas Linux, and the subset is one desktop with many
near-identical frames. Their rows keep split `held_out` in `meta.jsonl` (so indexes stay aligned with
`crops.npy`); the label list, training, validation, calibration and our own test split never use them.

Two analysis scripts are not part of the build:

- `profile_florence.py --icons 128 --repeats 3` times the parts of Florence-2 captioning on CPU
  (writes `results/icon_captioner/florence_profile_cpu.json`).
- `export_vision_tower.py --crops data/icons` is a spike on ONNX Runtime and INT8 for the image path
  (calibrates on train crops, measures on val crops; writes `results/icon_captioner/vision_tower_runtime.json`
  and `vision_*.onnx` in `weights/icon_captioner/florence2/spike/`, which the pipelines do not use).

## Weights layout

```
weights/icon_captioner/
  classifier/                  what the icon_classifier pipelines load
    model_fp32.onnx            input "crops" float32 (N, 3, 64, 64) in [0, 255], output "logits"
    model_int8.onnx            static INT8 (QDQ, per-channel)
    labels.json                class id -> label name
  classifier_runs/<arch>/      one folder per trained architecture
    model.pt  labels.json  metrics.json  model_fp32.onnx  model_int8.onnx  quant_check.json
  florence2/<level>/           one folder per level; written by export_compressed
    prune_config.json          which windows, blocks, layers and vocabulary rows are kept
    config.json                original Florence-2 architecture config
    model.safetensors          pruned, fine-tuned weights (used on CUDA)
    vision_fp32.onnx  vision_int8.onnx    image path
    lm_fp32.pt  lm_int8.pt     language model state dicts
    finetune.json              level, config, per-epoch val exact match, parameter counts
```

Notes for each teammate and the disclaimers on these results are in
[`docs/icon_captioner_team_notes.md`](../../docs/icon_captioner_team_notes.md).

Weights are not in git. They are on the team's Hugging Face repo under `icon_captioner/` (7.7 GB; the
classifier alone is 19.8 MB), at the revision pinned as `TEAM_WEIGHTS_REV` in `fastparse/paths.py` (`30f1694`):
`python scripts/fetch_weights.py icon_captioner` or `python scripts/fetch_weights.py icon_captioner/classifier`.
The steps above rebuild them from scratch.

## The label list

`build_labels.py` normalizes the train-split captions of the original captioner (lowercase, letters, digits and spaces only),
embeds the frequent ones, clusters them, and names each cluster after its most frequent caption. Rare and
unseen captions join the nearest cluster if close enough, else `other`. Labels with too few examples, or
beyond the largest `--max-labels`, also become `other`. `fastparse/icon_labels.py` has the logic.

To change it, edit `data/icon_labels/overrides.json` and re-run step 3 (then retrain the classifier):

- `"labels"`: cluster name to another label name (merge or rename) or `"other"` (drop the cluster).
  Chains are followed; a cycle raises an error.
- `"captions"`: normalized caption to a label name; pins that one caption to the label and removes it from
  its cluster. Overrides in `"labels"` still apply to the target name.

An unknown key raises `ValueError` (a `labels` key that is not a cluster name, or a `captions` key that is
not a caption seen in the dataset). So after changing `--distance-threshold` or the data, some old keys may
need removing. `label_map.json` and `labels.json` are checked in; `label_stats.json` shows label counts and
the `other` rate per split.

## Measuring

Label agreement with the original captioner, on CPU (write `results/icon_captioner/agreement_<name>.json`):

```bash
.venv/bin/python -I experiments/icon_captioner/eval_agreement.py --variants icon_classifier florence2_medium
.venv/bin/python -I experiments/icon_captioner/eval_agreement.py --variants florence2_none --dev
.venv/bin/python -I experiments/icon_captioner/eval_agreement.py --variants icon_classifier --screens DIR --tag test150 [--exclude ids.txt]
```

By default it captions the held-out icon crops of `--split` (default `test`; `--limit N` for a seeded subset).
`--dev` instead parses the dev screenshots with the baseline and captions the same boxes with each variant
(`agreement_dev_<name>.json`). `--screens DIR --tag T` does the same on every `*.png` under DIR (recursive;
`agreement_T_<name>.json`, with `by_group` per first folder, `.` for files directly in DIR); `--exclude FILE`
skips the ids listed in it (one per line, path relative to DIR without `.png`, for example `web/shop_01`) and records `excluded`. It reports exact caption match and label agreement with the original captioner, and the same numbers on the `unseen` rows: test crops
whose pixels (by sha1) do not occur among the train crops (11,797 of the 15,374 test icons).

The training scripts write `metrics.json`, `quant_check.json` and `finetune.json` next to the weights, which are
git-ignored. `results/icon_captioner/training/` holds copies of those files (for example
`classifier_efficientnet_lite0_metrics.json`, `florence2_medium_finetune.json`); the copies are the committed evidence.

Speed, with the same protocol as the official runs (one pipeline at a time, with nothing else running on the
machine; the numbers are not official unless the run is on a reference machine, and mine are from my laptop,
on the 11 dev screenshots):

```bash
.venv/bin/fastparse-eval --pipeline icon_classifier --tasks speed --split dev --device cpu
```

Label accuracy against the test labels, and the command that fills a pipeline's row of the paper table on the
reference machine (`scripts/make_tables.py compare` takes one split, so speed and icons must both be on `test`
there):

```bash
.venv/bin/fastparse-eval --pipeline icon_classifier --device cpu --split test --tasks icons --label-map data/icon_labels/label_map.json
.venv/bin/fastparse-eval --pipeline <p> --device cpu --split test --tasks speed,icons --label-map data/icon_labels/label_map.json
```

## Known constraints

- Always install through `requirements.txt`. A bare `pip install sentence-transformers` upgrades
  `transformers` and breaks Florence-2's remote code.
- Use `efficientnet_lite0`, not `tf_efficientnet_lite0`: the latter's dynamic padding breaks static INT8.
- PyTorch CPU convolutions are very slow on Apple Silicon, so CPU inference goes through ONNX Runtime.
- MPS runs must release the buffer cache (`torch.mps.empty_cache()`, already done in the dataset build and
  the Florence-2 fine-tune) or memory grows past 20 GB.
- `weights/`, `data/icons/` and `data/screens/public/` are git-ignored; the label files are not.
