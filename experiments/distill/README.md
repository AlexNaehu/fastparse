# Distilled detector

Trains a small YOLO11 student (n or s) to copy a large screen-element detector, then exports
it to INT8 OpenVINO. Training runs in Colab. Nothing in this folder is imported by `fastparse`.

- `tinymlfinal.py`: Colab notebook, exported as a script (cells with `!` are shell commands,
  so open it in Colab rather than running it with `python`). Committing the `.ipynb` here too
  is fine; clear its outputs first.

## Teacher

The project baseline's detector is OmniParser V2's YOLO11-m (one class, `icon`), at
`weights/icon_detect/model.pt` after `scripts/setup_third_party.py`, or on Hugging Face as
`microsoft/OmniParser-v2.0`, file `icon_detect/model.pt`. A student meant to replace the
baseline's detector should be distilled from that model; see `docs/SPEC.md` section 2. The
current notebook uses docling's ScreenParser (YOLO11-L, multi-class) as the teacher.

## Sharing the weights

Checkpoints go in the team's private Hugging Face model repo (`TEAM_WEIGHTS_REPO` in
`fastparse/paths.py`), under `distill/<run name>/`:

```bash
huggingface-cli login     # once
huggingface-cli upload <TEAM_WEIGHTS_REPO> runs/yolo11s_640_kd_v1/weights/best.pt distill/yolo11s_640/best.pt
huggingface-cli upload <TEAM_WEIGHTS_REPO> runs/yolo11s_640_kd_v1/weights/best_int8_openvino_model distill/yolo11s_640_int8_openvino_model
```

The upload prints a commit hash. Put it in `TEAM_WEIGHTS_REV` in `fastparse/paths.py`, so
everyone evaluates the same file.

## Evaluating

```bash
python scripts/fetch_weights.py distill
fastparse-eval --pipeline distilled_yolo --device cpu --split test --tasks speed,detector
```

`distilled_yolo` is registered at the bottom of `fastparse/pipeline.py`. Change its
`DISTILL_WEIGHTS` path to evaluate another run (an OpenVINO folder works too). Report numbers
from `fastparse-eval`, not the notebook's `results.csv`: the notebook's `infer_ms` covers only
the forward pass, and its validation split comes from ScreenParse, not our test set.
