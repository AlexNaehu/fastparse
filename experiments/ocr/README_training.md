# Training the text reader on a GPU

`train_reader.py` runs on CUDA, MPS or CPU. The lines it trains on (`data/reader_train/`, about 1 GB of
crops) are built on the Mac, because the synthetic lines use macOS fonts and the real lines come from
headless Chrome captures. They reach the GPU machines through the team's private Hugging Face repo.

## 1. On the Mac: build and upload the data

```bash
python experiments/ocr/build_line_dataset.py synth --n 60000
python experiments/ocr/build_line_dataset.py synth2 --n 60000
python experiments/ocr/build_line_dataset.py desktop
python experiments/ocr/build_real_lines.py ...           # real web lines with DOM text (train + val)
bash experiments/ocr/pack_reader_data.sh                  # -> <TEAM_WEIGHTS_REPO>/ocr/reader_data/reader_train.tar
```

`pack_reader_data.sh` prints the commit of the upload. Pass it as `READER_DATA_REV` (ORCD) or
`DATA_REV` (Colab), so a run uses exactly that dataset.

## 2a. MIT ORCD through the Compute Balancer

One-time setup: give ORCD your Hugging Face login. This copies the token file. Duo will ask for approval.

```bash
ssh orcd-login.mit.edu 'mkdir -p ~/.cache/huggingface'
scp ~/.cache/huggingface/token orcd-login.mit.edu:.cache/huggingface/token
```

Then push the branch, because the balancer runs the pushed commit, and submit:

```text
command:  bash experiments/ocr/remote_train.sh --width 256 --name full_v2 --epochs 10 --lr 2e-4 --batch 128
gpus 1, cpus 8, mem_gb 32, est_hours 2, needs_internet true, env READER_DATA_REV=<hash>
```

The first job builds the venv (uv + Python 3.12 + torch) and unpacks the data into
`~/fastparse-cache/` on the shared home, about 10 minutes. Later jobs reuse both. Checkpoints land in
the job's output folder and in `~/fastparse-cache/runs/`.

## 2b. Colab (A100)

Open `experiments/ocr/train_reader_colab.ipynb` in Colab and pick an A100 runtime. Add a secret
`HF_TOKEN` (left bar, key icon). Then edit `RUNS` and run all cells. Results go to
`MyDrive/fastparse_reader_runs/`.

## 3. Back on the Mac

Put `english_g2_<name>.pth` in `weights/ocr/reader/`, then run:

```bash
python experiments/ocr/export_reader_onnx.py --weights weights/ocr/reader/english_g2_<name>.pth
python experiments/ocr/quantize_reader_onnx.py --fp32 weights/ocr/reader/english_g2_<name>_fp32.onnx
fastparse-ocr-bench --split dev --labels baseline --boxes cache --reader easyocr_onnx:model=<name>_both_int8
```

Official timing stays on the Mac CPU.

## The v2 recipe

1. **Full-size reader** (`--width 256`) with 14 extra output characters (`°’‘“”–—•…×©®™→`). Train it
   on exact labels (synth, synth2, real web lines), plus the baseline's readings of desktop lines. The
   teacher (english_g2) is distilled only on lines it already reads correctly (`--kd-on agree`). The
   checkpoint is chosen by CER against the true text on real val lines.
2. **Prune from it:** `--width 128 --teacher weights/ocr/reader/english_g2_full_v2.pth`. Then INT8, as
   before.

Fixed in v2: `evaluate()` used to leave the teacher in training mode, so v1's KD targets used BatchNorm
batch statistics instead of the trained running statistics.
