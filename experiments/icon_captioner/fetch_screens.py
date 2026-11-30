"""Fetch public GUI screenshots into a local pool and write one index file.

Downloads (pinned commits) the Linux/macOS parts of OS-Atlas, UI-Vision, Screen2AX-Tree and
OmniACT, plus twelve parquet files of ScreenParse web screenshots, extracts whole screenshots,
deletes the archives, and writes <out>/index.jsonl with one row per unique screenshot (>= 400 px
wide, openable by PIL, deduplicated by file sha1 across datasets). ScreenParse screenshots are
extracted with their URL host, but indexed only when the host is known and not a team test site
(see team_test_sites.txt; the file is read each time the index is built, also for ScreenParse rows
kept from an earlier index). Downloaded data is only read as images/zip/parquet.

    .venv/bin/python -I experiments/icon_captioner/fetch_screens.py [--out data/screens/public] [--datasets os_atlas ui_vision screen2ax omniact screenparse]
"""
import argparse
import fnmatch
import hashlib
import io
import json
import re
import time
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download, list_repo_files
from huggingface_hub.errors import HfHubHTTPError
from PIL import Image

# name -> (repo, pinned commit, files to download)
SOURCES = {
    "os_atlas": ("OS-Copilot/OS-Atlas-data", "e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f",
                 ["desktop_domain/linux_images.zip", "desktop_domain/macos_images.zip"]),
    "ui_vision": ("ServiceNow/ui-vision", "766c66aeffef16608d4916525902d9fb2598d7ce", ["images/*"]),
    "screen2ax": ("macpaw-research/Screen2AX-Tree", "be62204c771ab82b40640252408d1e98102abf0c", ["data/*.parquet"]),
    "omniact": ("Writer/omniact", "5e4bcb26745afc8d58ba9519ea9c9fb832386d26", ["data.zip"]),
    "screenparse": ("docling-project/screenparse", "bc0113f94e262ac39bf881c60547a09b5b4e4462",
                    # the files are sorted by host: the first three, then every 160th, to cover the whole alphabet
                    [f"train/{i:06d}.parquet" for i in (0, 1, 2, *range(160, 1441, 160))]),
}
TEST_SITES_FILE = Path(__file__).with_name("team_test_sites.txt")
IMG_EXT = {".png", ".jpg", ".jpeg", ".webp"}
OMNIACT_MAX = 1500


def sha1(data):
    return hashlib.sha1(data).hexdigest()


def hf(fn, *args, **kwargs):
    while True:
        try:
            return fn(*args, **kwargs)
        except HfHubHTTPError as e:
            if e.response.status_code != 429:
                raise
            time.sleep(60)  # HF rate limit: wait and retry


def host_of(url):
    return (urlparse(url).hostname or "").removeprefix("www.")


def is_test_site(host, words):
    return any(label in words for label in host.split("."))


def indexable(host, words):
    return bool(host) and not is_test_site(host, words)


def read_test_sites(path=TEST_SITES_FILE):
    return frozenset(w.strip() for w in path.read_text().splitlines() if w.strip() and not w.startswith("#"))


def extract_screenparse(root):
    """Write each screenshot's bytes unchanged; keep url hosts in hosts.json (the parquet is deleted later).

    Every row with a safe id and a decodable image is extracted; the test-site filter runs when the index is built.
    """
    hosts = {}
    for p in sorted(root.glob("train/*.parquet")):
        for batch in pq.ParquetFile(p).iter_batches(batch_size=16, columns=["id", "image", "url"]):
            for row in batch.to_pylist():
                if not re.fullmatch(r"[\w.-]+", row["id"]):
                    continue
                data = row["image"]["bytes"]
                try:
                    with Image.open(io.BytesIO(data), formats=["PNG", "JPEG", "WEBP"]) as im:
                        im.verify()
                        ext = im.format.lower()
                except (OSError, SyntaxError):
                    continue
                (root / f"{row['id']}.{ext}").write_bytes(data)
                hosts[f"{row['id']}.{ext}"] = host_of(row["url"])
    (root / "hosts.json").write_text(json.dumps(hosts))


def extract_zip(zpath, dest, keep=lambda name: True):
    with zipfile.ZipFile(zpath) as z:
        for name in z.namelist():
            target = (dest / name).resolve()
            if Path(name).suffix.lower() in IMG_EXT and keep(name) and dest.resolve() in target.parents:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(name))


def prepare(name, root):
    """Download and extract one dataset into root, then delete its archives."""
    repo, sha, patterns = SOURCES[name]
    # snapshot_download silently returns a partial dir when rate limited, so fetch file by file
    # exact file names are fetched without listing the repo (ScreenParse has 935 GB of files)
    exact = not any(c in pat for pat in patterns for c in "*?[")
    files = patterns if exact else [f for f in hf(list_repo_files, repo, repo_type="dataset", revision=sha)
                                    if any(fnmatch.fnmatch(f, pat) for pat in patterns)]
    for f in files:
        hf(hf_hub_download, repo, f, repo_type="dataset", revision=sha, local_dir=root)
    if name == "os_atlas":
        for z in sorted(root.glob("desktop_domain/*_images.zip")):
            extract_zip(z, root / z.name.split("_")[0])
    elif name == "omniact":
        with zipfile.ZipFile(root / "data.zip") as z:
            images = [n for n in z.namelist() if Path(n).suffix.lower() in IMG_EXT]
        keep = set(sorted(images, key=lambda n: sha1(n.encode()))[:OMNIACT_MAX])
        extract_zip(root / "data.zip", root, keep.__contains__)
    elif name == "screen2ax":
        n = 0
        for p in sorted(root.glob("data/*.parquet")):
            for batch in pq.ParquetFile(p).iter_batches(batch_size=16, columns=["image"]):
                for img in batch.column("image").to_pylist():
                    (root / f"{n:05d}.png").write_bytes(img["bytes"])
                    n += 1
    elif name == "screenparse":
        extract_screenparse(root)
    for z in [*root.glob("desktop_domain/*.zip"), root / "data.zip", *root.glob("data/*.parquet"),
              *root.glob("train/*.parquet")]:
        z.unlink(missing_ok=True)
    (root / ".done").touch()


def platform_app(name, rel, hosts=None):
    parts = rel.parts
    if name == "screenparse":
        return "web", hosts[rel.name]
    if name == "os_atlas":
        return parts[0], None
    if name == "screen2ax":
        return "macos", None
    if name == "omniact":
        if parts[2] in ("web", "web_old"):
            return "web", parts[3]
        app = parts[3]
        return ("linux" if app.startswith("linux_") else "windows" if app.startswith("windows_") else "macos"), app
    return None, None


def unselected_rows(old_rows, selected):
    """Existing index rows of datasets that are not being re-scanned, grouped by dataset."""
    return {n: [r for r in old_rows if r["dataset"] == n] for n in SOURCES if n not in selected}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/screens/public")
    ap.add_argument("--datasets", nargs="+", choices=list(SOURCES), default=list(SOURCES))
    args = ap.parse_args()
    out = Path(args.out)
    for name in args.datasets:
        if not (out / name / ".done").exists():
            prepare(name, out / name)
    index = out / "index.jsonl"
    old_rows = [json.loads(line) for line in index.read_text().splitlines()] if index.exists() else []
    kept = unselected_rows(old_rows, args.datasets)
    words, skipped = read_test_sites(), 0
    seen, rows, filtered = set(), [], False
    for name in SOURCES:
        root = out / name
        if kept.get(name):  # not selected: keep its rows as they are, but still dedupe against them
            krows = kept[name]
            if name == "screenparse":  # the host is stored in the row's app field
                skipped += sum(is_test_site(r["app"], words) for r in krows)
                krows = [r for r in krows if indexable(r["app"], words)]
                filtered = True
            seen.update(sha1(Path(r["path"]).read_bytes()) for r in krows)
            rows.extend(krows)
            continue
        hosts = json.loads((root / "hosts.json").read_text()) if name == "screenparse" and root.exists() else None
        for p in sorted(root.rglob("*")) if root.exists() else []:
            rel = p.relative_to(root)
            if p.suffix.lower() not in IMG_EXT or any(s.startswith(".") for s in rel.parts):
                continue
            if hosts is not None and not indexable(hosts[rel.name], words):
                skipped += is_test_site(hosts[rel.name], words)
                continue
            h = sha1(p.read_bytes())
            try:
                with Image.open(p) as im:
                    width, height = im.size
            except OSError:
                continue
            if width < 400 or h in seen:
                continue
            seen.add(h)
            platform, app = platform_app(name, rel, hosts)
            stem = "_".join(rel.with_suffix("").parts)
            rows.append({"id": f"{name}/{stem}", "dataset": name, "path": p.as_posix(),
                         "width": width, "height": height, "platform": platform, "app": app})
    if filtered or "screenparse" in args.datasets:
        print(f"screenparse: skipped {skipped} rows as team test sites")
    ids = {r["id"] for r in rows}  # drop pre-cut "_subN" crops whose whole original is indexed
    rows = [r for r in rows if re.sub(r"_sub\d+$", "", r["id"]) not in ids - {r["id"]}]
    with open(out / "index.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} screenshots indexed in {out / 'index.jsonl'}")


if __name__ == "__main__":
    main()
