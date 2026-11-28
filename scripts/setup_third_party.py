"""Fetch the pinned OmniParser repo and V2 weights (idempotent).

    python scripts/setup_third_party.py
"""
import shutil
import subprocess

from fastparse import paths


def main() -> None:
    repo = paths.OMNIPARSER_REPO
    if not repo.exists():
        subprocess.run(["git", "clone", "https://github.com/microsoft/OmniParser.git", str(repo)], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != paths.OMNIPARSER_COMMIT:
        subprocess.run(["git", "-C", str(repo), "fetch", "--depth", "1", "origin", paths.OMNIPARSER_COMMIT], check=True)
        subprocess.run(["git", "-C", str(repo), "checkout", paths.OMNIPARSER_COMMIT], check=True)

    caption = paths.WEIGHTS / "icon_caption_florence"
    if not (paths.WEIGHTS / "icon_detect" / "model.pt").exists() or not (caption / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        snapshot_download("microsoft/OmniParser-v2.0", revision=paths.OMNIPARSER_WEIGHTS_REV,
                          allow_patterns=["icon_detect/*", "icon_caption/*"], local_dir=str(paths.WEIGHTS))
        if (paths.WEIGHTS / "icon_caption").exists():
            shutil.rmtree(caption, ignore_errors=True)
            (paths.WEIGHTS / "icon_caption").rename(caption)
    print(f"OmniParser {paths.OMNIPARSER_COMMIT[:8]} and weights {paths.OMNIPARSER_WEIGHTS_REV[:8]} ready")


if __name__ == "__main__":
    main()
