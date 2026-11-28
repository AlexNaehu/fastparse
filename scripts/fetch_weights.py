"""Download team checkpoints from the shared Hugging Face repo into weights/ (idempotent).

    python scripts/fetch_weights.py                 # every folder in the repo
    python scripts/fetch_weights.py distill         # only weights/distill/

The repo is private: log in once with `huggingface-cli login`, or set HF_TOKEN.
Repo id and pinned revision are TEAM_WEIGHTS_REPO / TEAM_WEIGHTS_REV in fastparse/paths.py.
"""
import argparse
import sys

from fastparse import paths


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="*", help="top-level folders to fetch (default: all)")
    args = ap.parse_args()

    if not paths.TEAM_WEIGHTS_REPO:
        sys.exit("TEAM_WEIGHTS_REPO is not set in fastparse/paths.py; nothing to fetch")
    from huggingface_hub import snapshot_download

    patterns = [f"{f.strip('/')}/*" for f in args.folders] or None
    snapshot_download(paths.TEAM_WEIGHTS_REPO, revision=paths.TEAM_WEIGHTS_REV, allow_patterns=patterns,
                      local_dir=str(paths.WEIGHTS))
    print(f"{paths.TEAM_WEIGHTS_REPO}@{paths.TEAM_WEIGHTS_REV} -> {paths.WEIGHTS}")


if __name__ == "__main__":
    main()
