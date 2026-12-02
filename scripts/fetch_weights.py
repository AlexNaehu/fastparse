"""Download team checkpoints from the shared Hugging Face repo into weights/ (idempotent).

    python scripts/fetch_weights.py                 # every model folder in the repo
    python scripts/fetch_weights.py distill         # only weights/distill/
    python scripts/fetch_weights.py ocr/reader      # only the OCR text readers (easyocr_onnx), weights/ocr/reader/
    python scripts/fetch_weights.py --screens       # the test screenshots, into data/screens/

Screenshots of the test split are not in git (they are large, and live web pages change, so they
can't be recaptured identically); the repo keeps them under data/screens/, mirroring this repo.

The repo is private: log in once with `huggingface-cli login`, or set HF_TOKEN.
Repo id and pinned revision are TEAM_WEIGHTS_REPO / TEAM_WEIGHTS_REV in fastparse/paths.py.
"""
import argparse
import sys

from fastparse import paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="folders to fetch, e.g. distill or ocr/reader (default: all)")
    ap.add_argument("--screens", action="store_true", help="fetch the test screenshots into data/screens/")
    args = ap.parse_args()

    if not paths.TEAM_WEIGHTS_REPO:
        sys.exit("TEAM_WEIGHTS_REPO is not set in fastparse/paths.py; nothing to fetch")
    from huggingface_hub import snapshot_download

    if args.screens:
        snapshot_download(paths.TEAM_WEIGHTS_REPO, revision=paths.TEAM_WEIGHTS_REV, allow_patterns=["data/screens/*"],
                          local_dir=str(paths.ROOT))
        print(f"{paths.TEAM_WEIGHTS_REPO}@{paths.TEAM_WEIGHTS_REV} -> {paths.DATA / 'screens'}")
        return
    patterns = [f"{f.strip('/')}/*" for f in args.folders] or None
    snapshot_download(paths.TEAM_WEIGHTS_REPO, revision=paths.TEAM_WEIGHTS_REV, allow_patterns=patterns,
                      ignore_patterns=["data/*"], local_dir=str(paths.WEIGHTS))
    print(f"{paths.TEAM_WEIGHTS_REPO}@{paths.TEAM_WEIGHTS_REV} -> {paths.WEIGHTS}")


if __name__ == "__main__":
    main()
