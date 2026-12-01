# Distilled detector

Trains a small YOLO11 student (`yolo11n` or `yolo11s`, at `640` or `1280` px) via feature-based
knowledge distillation, then exports it to INT8 OpenVINO for CPU inference. Training runs in
Colab. Nothing in this folder is imported by `fastparse`.

- `distillation_training.ipynb`: the Colab notebook (open it in Colab; it mounts Google Drive and
  needs a GPU for training).

## Teacher and baseline

- **Teacher:** `docling-project/ScreenParser` (YOLO11-L, 55 UI classes), used via Ultralytics'
  `distill_model` feature-distillation loss (`dis=6.0`) on the ScreenParse dataset.
- **Baseline:** OmniParser V2's YOLO11-m (1 class, `icon`), at `weights/icon_detect/model.pt`
  after `scripts/setup_third_party.py`, or on Hugging Face as `microsoft/OmniParser-v2.0`
  (`icon_detect/model.pt`).

At inference time, the 55-class student works as a drop-in replacement for OmniParser's 1-class
detector by treating all predicted boxes as UI regions. In the notebook's comparison cell, both
models (and the YOLO11-L teacher) are evaluated with `single_cls=True` for class-agnostic
localization comparisons.

## Resuming 1280px runs in Colab

Colab sessions can hit System RAM limits when resuming `1280px` distillation runs because
`resume=True` reloads the original `workers` and `cache` settings stored in `last.pt`. The
notebook includes a resume cell that patches `last.pt` (`workers=0`, `cache=False`, `batch=4`)
before calling `YOLO(last_pt).train(resume=True)`.

## Sharing the weights

Checkpoints go in the team's private Hugging Face model repo (`TEAM_WEIGHTS_REPO` in
`fastparse/paths.py`), under `distill/<run name>/`. Upload both the FP32 checkpoint (`best.pt`)
and the quantized OpenVINO INT8 directory (`best_int8_openvino_model/`, which must include
`best.xml`, `best.bin`, and `metadata.yaml`):

```bash
hf auth login     # once (needs a Write token)
hf upload <TEAM_WEIGHTS_REPO> runs/yolo11s_1280_kd_v1/weights/best.pt distill/yolo11s_1280/best.pt
hf upload <TEAM_WEIGHTS_REPO> runs/yolo11s_1280_kd_v1/weights/best_int8_openvino_model distill/yolo11s_1280_int8_openvino_model