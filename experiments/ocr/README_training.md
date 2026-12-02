# Training the text reader (reader v2)

`train_reader.py` retrains EasyOCR's `english_g2` reader (VGG → BiLSTM → CTC, 64 px lines) and prunes it.
It runs on CUDA, MPS or CPU. The result used by the `ocr_reader_v2_int8` pipeline is `p50_v2_both_int8`
(on the team's Hugging Face repo under `ocr/reader/`; `python scripts/fetch_weights.py ocr/reader`).

## Results (real validation lines, true text)

4,119 lines from 29 web pages outside the test split, text taken from the page DOM, each line read alone
(`eval_real_val.py`). Speed: reader median ms per test screenshot, Apple M2 Pro CPU, cached CRAFT boxes
(`bench_all_readers.sh`; timing only, scored against the baseline's readings, never the true test labels).

| Reader | Params | Size | ms | Speedup | CER | Exact lines | "°" lines exact |
|---|---|---|---|---|---|---|---|
| easyocr (baseline) | 3.78M | 15.1 MB | 675 | 1.0x | 0.036 | 0.77 | 0.00 |
| both_int8 (baseline, INT8) | 3.78M | 3.9 MB | 177 | 3.8x | 0.037 | 0.76 | 0.00 |
| p25 v1, INT8 | 2.14M | 2.2 MB | 120 | 5.6x | 0.029 | 0.83 | 0.00 |
| p50_r5 v1, INT8 | 0.96M | 1.0 MB | 78 | 8.7x | 0.031 | 0.81 | 0.00 |
| full_v2, INT8 | 3.78M | 3.9 MB | 177 | 3.8x | 0.023 | 0.90 | 0.98 |
| **p50_v2, INT8** | **0.96M** | **1.0 MB** | **78** | **8.7x** | **0.023** | **0.91** | **0.99** |

INT8 costs at most 0.001 CER on every model. Per-model and per-subset numbers (box source, small text,
all caps): `results/reader_val/*.json`.

## What v2 changed

- **True labels.** v1 learned from the baseline's own readings, so it copied the baseline's mistakes. v2
  trains on exact text: real web lines (`build_real_lines.py`: Playwright + Chrome, text from the DOM, crops
  on both DOM boxes and matched CRAFT boxes, page lists in `data/reader_pages_{train,val}.tsv`) and
  synthetic lines (`build_line_dataset.py synth` and `synth2`: small, outlined, coloured and map-style text,
  box jitter). Desktop lines still use the baseline's readings (confidence ≥ 0.5).
- **14 extra output characters** (`°’‘“”–—•…×©®™→`; english_g2 has no `°`): 111 classes.
- **Distillation only where the teacher is right** (`--kd-on agree`).
- **Model choice on true text** (real-val CER), never on the test split.

## Running it

### On the Mac (MPS)

```bash
python experiments/ocr/build_real_lines.py capture train --channel chrome    # and: capture val
python experiments/ocr/build_real_lines.py lines val --device mps            # + sheets val, hand checks
nohup bash experiments/ocr/train_v2_mac.sh >> data/reader_train/runs/chain.log 2>&1 &
```

`train_v2_mac.sh` cuts the training lines, then trains full_v2 → p50_v2 → p25_v2 and scores them. About
25 minutes per full-size epoch and 10–13 minutes per student epoch on an M2 Pro.

### On a Colab A100

1. `bash experiments/ocr/pack_colab_bundle.sh` → `data/reader_train/fastparse_reader_bundle.tar` (code +
   lines + base weights, 1.3 GB). After code-only changes, `--code-only` makes a 10 MB `fastparse_code.tar`
   that the notebook unpacks on top.
2. Upload the tar(s) to `MyDrive/fastparse/` (set `USE_DRIVE = True`), or to `/content/` with the VS Code
   Colab extension's *Upload to Colab*.
3. Run `experiments/ocr/train_reader_colab.ipynb` on an A100 runtime: full-size reader, p25 and p50
   students, ONNX + INT8, and real-val scores for every epoch and INT8 model.

### Checkpoints

`train_reader.py` saves `english_g2_<name>_ep<N>.pth` after every epoch, and `english_g2_<name>.pth` is the
newest epoch (`--keep best` keeps the lowest real-val CER epoch instead; the log records both).

## Export, quantize, score, time

```bash
python experiments/ocr/export_reader_onnx.py --weights weights/ocr/reader/english_g2_<name>.pth
python experiments/ocr/quantize_reader_onnx.py --fp32 weights/ocr/reader/english_g2_<name>_fp32.onnx \
    --calib-split real --variants both                  # calibrated on real training lines
python experiments/ocr/eval_real_val.py <name> weights/ocr/reader/english_g2_<name>_both_int8.onnx
bash experiments/ocr/bench_all_readers.sh               # every reader: export, accuracy, CPU timing
```

Official timing stays on the Mac CPU.

## Older paths

`pack_reader_data.sh` + `remote_train.sh` run the same training on MIT ORCD through the Compute Balancer,
with the data on the team's Hugging Face repo. ORCD needs a Hugging Face login once
(`scp ~/.cache/huggingface/token orcd-login.mit.edu:.cache/huggingface/token`).
