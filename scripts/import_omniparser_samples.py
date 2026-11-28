"""Add OmniParser's own desktop screenshots to data/ as the unlabeled "dev" split.

Used for Phase-1 profiling before our own test set exists. Complexity buckets
are fixed once from the element count of the baseline without captioning
(OCR + detector + merge), so every pipeline is grouped the same way:
simple < 60 elements <= medium < 150 <= busy.

    python scripts/import_omniparser_samples.py
"""
import json
import shutil

from PIL import Image

from fastparse import paths
from fastparse.components.omniparser_v2 import EasyOCRFullScreen, YoloDetector
from fastparse.pipeline import Pipeline

DESKTOP = ["windows.png", "windows_vm.png", "google_page.png", "saved_image_demo.png", "word.png", "onenote.png",
           "excel.png", "windows_home.png", "windows_multitab.png", "teams.png", "demo_image.jpg"]
APPS = {"windows": "Windows desktop", "windows_vm": "Windows desktop", "google_page": "Edge (Google)",
        "saved_image_demo": "Word", "word": "Word", "onenote": "OneNote", "excel": "Excel",
        "windows_home": "Windows desktop", "windows_multitab": "Edge (multi-tab)", "teams": "VS Code + Teams",
        "demo_image": "Windows desktop"}


def bucket(n: int) -> str:
    return "simple" if n < 60 else "medium" if n < 150 else "busy"


def main() -> None:
    dst = paths.DATA / "screens" / "omniparser_samples"
    dst.mkdir(parents=True, exist_ok=True)
    manifest_path = paths.DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"images": [], "sequences": []}
    by_id = {e["id"]: e for e in manifest["images"]}

    pipe = Pipeline("count", YoloDetector(), EasyOCRFullScreen(), captioner=None, merge_iou=0.7)
    for name in DESKTOP:
        stem = name.rsplit(".", 1)[0]
        shutil.copy(paths.OMNIPARSER_REPO / "imgs" / name, dst / name)
        img = Image.open(dst / name)
        n = len(pipe.parse(img).elements)
        by_id[f"omni_{stem}"] = {
            "id": f"omni_{stem}", "image": f"screens/omniparser_samples/{name}", "label": None, "split": "dev",
            "app": APPS[stem], "complexity": bucket(n), "n_elements_baseline": n,
            # Windows display scaling is unknown for these; wide captures are assumed 200%.
            "scale": 2 if img.size[0] > 2500 else 1, "source": "omniparser_samples"}
        print(f"{name:22s} {img.size[0]}x{img.size[1]} elements={n:4d} -> {bucket(n)}")
    manifest["images"] = sorted(by_id.values(), key=lambda e: (e["split"], e["id"]))
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {manifest_path}")


if __name__ == "__main__":
    main()
