"""Phase B: build the YOLO-prune training pool and held-out set (PLAN.md §4).

Stages (run in order; each caches its output so reruns are cheap):

    .venv/bin/python experiments/YOLO-prune/build_data.py sp-meta      # ScreenParse metadata pre-screen
    .venv/bin/python experiments/YOLO-prune/build_data.py sp-images    # download candidate web pages
    .venv/bin/python experiments/YOLO-prune/build_data.py osatlas      # OS-Atlas Windows + macOS candidates
    .venv/bin/python experiments/YOLO-prune/build_data.py count        # baseline box counts -> buckets
    .venv/bin/python experiments/YOLO-prune/build_data.py split        # sample train / held-out, write id lists

Images go to data/screens/yolo_prune/ (gitignored). Id lists and pinned dataset revisions go to
experiments/YOLO-prune/data/ (committed).
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).parent))
from common import EXP  # noqa: E402
from fastparse import paths  # noqa: E402

OUT = paths.DATA / "screens" / "yolo_prune"
CACHE = OUT / "_cache"
LISTS = EXP / "data"
SP_REPO = "docling-project/screenparse"
SP_REV = "bc0113f94e262ac39bf881c60547a09b5b4e4462"
SP_FILES = 1448
SP_META_FILES = 145          # every 10th parquet file -> ~145k rows of metadata, spread across the dataset
SP_META_COLS = ["id", "url", "width", "height", "num_elements"]


# --------------------------------------------------------------------------- test-set exclusions

def _site(url: str) -> str:
    """Registrable-ish domain: last two labels, or three for co.uk-style suffixes. Over-matching is harmless."""
    host = (urlparse(url).hostname or "").lower().removeprefix("www.")
    parts = host.split(".")
    n = 3 if len(parts) >= 3 and len(parts[-1]) == 2 and parts[-2] in {"co", "com", "ac", "org", "gov", "net", "edu"} else 2
    return ".".join(parts[-n:])


def test_sites() -> set[str]:
    m = json.loads((paths.DATA / "manifest.json").read_text())
    return {_site(e["url"]) for e in m["images"] if e["split"] == "test" and e.get("url")}


# --------------------------------------------------------------------------- ScreenParse

def _sp_fs():
    from huggingface_hub import HfFileSystem

    return HfFileSystem()


def _sp_path(i: int) -> str:
    return f"datasets/{SP_REPO}@{SP_REV}/train/{i:06d}.parquet"


def sp_meta():
    """Read only the small metadata columns of every 10th parquet file (no image bytes)."""
    import pyarrow.parquet as pq

    out = CACHE / "sp_meta.jsonl"
    if out.exists():
        print("cached:", out); return
    CACHE.mkdir(parents=True, exist_ok=True)
    fs = _sp_fs()
    files = list(range(0, SP_FILES, SP_FILES // SP_META_FILES))[:SP_META_FILES]

    def read(i):
        f = pq.ParquetFile(fs.open(_sp_path(i)))
        rows, start = [], 0
        for g in range(f.metadata.num_row_groups):
            t = f.read_row_group(g, columns=SP_META_COLS).to_pylist()
            rows += [{**r, "file": i, "rg": g} for r in t]
            start += len(t)
        return rows

    n = 0
    with open(out, "w") as fh, cf.ThreadPoolExecutor(8) as ex:
        for rows in ex.map(read, files):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            n += len(rows)
            print(f"\r{n} rows", end="", flush=True)
    print("\nwrote", out)


def sp_meta_rows():
    return [json.loads(l) for l in open(CACHE / "sp_meta.jsonl")]


SP_DENSE = 30          # ScreenParse's own element count; ~12% of pages. Pre-screen only: buckets use baseline counts.
SP_ROW_GROUPS = 100    # ~98 MB of images each
SP_KEEP_SPARSE = 1000  # random non-dense pages kept from the downloaded row groups


def _ext(b: bytes) -> str:
    return ".png" if b[:8] == b"\x89PNG\r\n\x1a\n" else ".jpg" if b[:2] == b"\xff\xd8" else ".webp" if b[8:12] == b"WEBP" else ".bin"


def sp_images():
    """Download the row groups richest in dense desktop pages; keep dense pages + a random sample of the rest."""
    import random

    import pyarrow.parquet as pq

    out_meta = CACHE / "sp_candidates.jsonl"
    if out_meta.exists():
        print("cached:", out_meta); return
    ts = test_sites()
    ok = [r for r in sp_meta_rows() if r["width"] >= 1024 and r["width"] > r["height"] and _site(r["url"]) not in ts]
    by_rg = {}
    for r in ok:
        by_rg.setdefault((r["file"], r["rg"]), []).append(r)
    # best row group per file (spreads the download across the dataset), then the densest of those
    best = {}
    for (f, g), rs in by_rg.items():
        n = sum(r["num_elements"] >= SP_DENSE for r in rs)
        if n > best.get(f, (None, -1))[1]:
            best[f] = ((f, g), n)
    chosen = sorted(best.values(), key=lambda x: -x[1])[:SP_ROW_GROUPS]
    print(f"{len(chosen)} row groups, {sum(n for _, n in chosen)} dense pages expected")
    dest = OUT / "web"; dest.mkdir(parents=True, exist_ok=True)
    fs = _sp_fs()
    random.seed(0)

    def fetch(key):
        f, g = key
        want = {r["id"]: r for r in by_rg[key]}
        t = pq.ParquetFile(fs.open(_sp_path(f))).read_row_group(g, columns=["id", "image"]).to_pylist()
        dense = [x for x in t if x["id"] in want and want[x["id"]]["num_elements"] >= SP_DENSE]
        sparse = [x for x in t if x["id"] in want and want[x["id"]]["num_elements"] < SP_DENSE]
        keep = dense + random.sample(sparse, min(len(sparse), SP_KEEP_SPARSE // SP_ROW_GROUPS + 1))
        rows = []
        for x in keep:
            b = x["image"]["bytes"]
            p = dest / f"{x['id']}{_ext(b)}"
            p.write_bytes(b)
            rows.append({**want[x["id"]], "source": "screenparse", "path": str(p.relative_to(paths.DATA))})
        return rows

    n = 0
    with open(out_meta, "w") as fh, cf.ThreadPoolExecutor(6) as ex:
        for rows in ex.map(fetch, [k for k, _ in chosen]):
            for r in rows:
                fh.write(json.dumps(r) + "\n")
            n += 1
            print(f"\r{n}/{len(chosen)} row groups", end="", flush=True)
    print("\nwrote", out_meta)


# --------------------------------------------------------------------------- OS-Atlas (Windows + macOS)

OA_REPO = "OS-Copilot/OS-Atlas-data"
OA_REV_PIN = "e3a4c90c5f6129c25efdaa0671b08a11f7cb8f3f"
OA_ARCH = {
    "windows": ([f"desktop_domain/windows_image_a{c}" for c in "abcd"], [20971520000] * 3 + [8547094907]),
    "macos": (["desktop_domain/macos_images.zip"], [5508597457]),
}
# Test-set apps (and Office siblings that share Word's ribbon), matched in the screenshot's accessibility text.
TEST_APP_RE = re.compile(r"LibreOffice|Firefox|Mozilla|\bWord\b|PowerPoint|\bExcel\b|AutoSave")
OA_TARGET = {"windows": 3761, "macos": 400}  # Windows: every screenshot at the 30 s gap
PHASH_MAX = 4  # max Hamming distance (of 64 bits) to count as a near-duplicate; 6 merged different screens (checked by eye)


class RangeFile:
    """Seekable read-only view over remote files concatenated (OS-Atlas Windows is a split zip)."""

    def __init__(self, urls_sizes):
        self.parts, self.size, self.pos = urls_sizes, sum(s for _, s in urls_sizes), 0

    def seekable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        import urllib.request

        n = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        out, start = b"", 0
        for url, size in self.parts:
            lo, hi = max(self.pos, start), min(self.pos + n, start + size)
            if lo < hi:
                out += _get_range(url, lo - start, hi - start - 1)
            start += size
        self.pos += len(out)
        return out


_CDN: dict[str, str] = {}


def _cdn(url: str, refresh: bool = False) -> str:
    """Resolve a huggingface.co/resolve link to its CDN URL once, so range reads skip the rate-limited redirect."""
    import urllib.request

    if refresh or url not in _CDN:
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD",
                                                           headers={"User-Agent": "yolo-prune-data"}), timeout=60) as r:
            _CDN[url] = r.geturl()
    return _CDN[url]


def _get_range(url: str, lo: int, hi: int) -> bytes:
    import time
    import urllib.error
    import urllib.request

    for attempt in range(8):
        try:
            req = urllib.request.Request(_cdn(url, refresh=attempt > 0), headers={"Range": f"bytes={lo}-{hi}",
                                                                                  "User-Agent": "yolo-prune-data"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if attempt == 7:
                raise
            wait = float(e.headers.get("Retry-After") or 0) or min(120, 5 * 2 ** attempt)
            time.sleep(wait if e.code == 429 else 2)
        except Exception:
            if attempt == 7:
                raise
            time.sleep(2 * (attempt + 1))


def _oa_zip(os_):
    import zipfile

    files, sizes = OA_ARCH[os_]
    base = f"https://huggingface.co/datasets/{OA_REPO}/resolve/{OA_REV_PIN}/"
    return zipfile.ZipFile(RangeFile([(base + f, s) for f, s in zip(files, sizes)]))


def _oa_json(os_):
    p = CACHE / f"osatlas_{os_}.json"
    if not p.exists():
        import urllib.request

        url = f"https://huggingface.co/datasets/{OA_REPO}/resolve/{OA_REV_PIN}/desktop_domain/{os_}_splited.json"
        urllib.request.urlretrieve(url, p)
    return json.load(open(p))


def _ts(name):
    import datetime as dt

    return dt.datetime.strptime(re.search(r"(\d{8}_\d{6})", name).group(1), "%Y%m%d_%H%M%S")


def osatlas_select(os_, min_gap_s):
    """Distinct full screenshots with accessibility text, no test apps, at least min_gap_s apart in time."""
    text = {}
    for r in _oa_json(os_):
        name = Path(r["img_filename"]).name
        if "_sub" not in name:
            text.setdefault(name, []).extend(e["instruction"] or "" for e in r["elements"])
    zf = _oa_zip(os_)
    seen, infos = set(), []
    for i in zf.infolist():
        name = i.filename.rsplit("/", 1)[-1]
        if name.endswith(".png") and "_sub" not in name and i.CRC not in seen:
            seen.add(i.CRC); infos.append(i)
    stats = {"distinct": len(infos)}
    infos = [i for i in infos if i.filename.rsplit("/", 1)[-1] in text]
    stats["with_text"] = len(infos)
    infos = [i for i in infos if not TEST_APP_RE.search(" ".join(text[i.filename.rsplit("/", 1)[-1]]))]
    stats["no_test_app"] = len(infos)
    infos.sort(key=lambda i: _ts(i.filename))
    chosen, last = [], None
    for i in infos:
        t = _ts(i.filename)
        if last is None or (t - last).total_seconds() >= min_gap_s:
            chosen.append(i); last = t
    stats[f"gap>={min_gap_s}s"] = len(chosen)
    return zf, chosen, stats


def osatlas(gap_windows="30", gap_macos="0"):
    """Select and download OS-Atlas Windows + macOS candidates, then drop near-duplicates by perceptual hash."""
    import random
    import threading

    import imagehash
    from PIL import Image

    out_meta = CACHE / "osatlas_candidates.jsonl"
    if out_meta.exists():
        print("cached:", out_meta); return
    random.seed(0)
    all_rows = []
    for os_, gap in (("windows", int(gap_windows)), ("macos", int(gap_macos))):
        zf, chosen, stats = osatlas_select(os_, gap)
        print(os_, stats)
        pick = sorted(random.sample(chosen, min(len(chosen), OA_TARGET[os_])), key=lambda i: _ts(i.filename))
        dest = OUT / os_; dest.mkdir(parents=True, exist_ok=True)
        local = threading.local()

        def fetch(info):
            if not hasattr(local, "zf"):
                local.zf = _oa_zip(os_)
            name = info.filename.rsplit("/", 1)[-1]
            p = dest / name
            if not p.exists() or p.stat().st_size != info.file_size:
                tmp = p.with_suffix(".part")
                tmp.write_bytes(local.zf.read(info))  # zipfile checks the CRC
                tmp.rename(p)
            return p

        with cf.ThreadPoolExecutor(3) as ex:
            files = list(ex.map(fetch, pick))
        # near-duplicates: walk in time order, drop an image within Hamming distance 6 of any kept one
        kept, hashes, bad, dup_log = [], [], 0, []
        drop_dir = OUT / "_dropped" / os_; drop_dir.mkdir(parents=True, exist_ok=True)
        for p in files:
            try:
                h = imagehash.phash(Image.open(p).convert("RGB"))
            except OSError:  # a few archived PNGs are truncated at the source
                bad += 1; p.unlink(); continue
            d = [h - k for k in hashes]
            j = min(range(len(d)), key=d.__getitem__) if d else None
            if j is not None and d[j] <= PHASH_MAX:
                dup_log.append({"dropped": p.name, "matches": kept[j].name, "distance": int(d[j])})
                p.rename(drop_dir / p.name); continue
            hashes.append(h); kept.append(p)
        (CACHE / f"near_dups_{os_}.json").write_text(json.dumps(dup_log, indent=0))
        print(f"  downloaded {len(files)}, corrupt {bad}, kept {len(kept)} after near-duplicate removal")
        all_rows += [{"id": f"{os_}_{p.stem}", "source": f"osatlas_{os_}", "path": str(p.relative_to(paths.DATA))}
                     for p in kept]
    with open(out_meta, "w") as fh:
        for r in all_rows:
            fh.write(json.dumps(r) + "\n")
    print("wrote", out_meta)


BUCKETS = ((60, "simple"), (150, "medium"), (10**9, "busy"))  # SPEC §6: simple < 60 <= medium < 150 <= busy


def bucket(n: int) -> str:
    return next(name for hi, name in BUCKETS if n < hi)


def candidates() -> list[dict]:
    rows = []
    for f in ("sp_candidates.jsonl", "osatlas_candidates.jsonl"):
        p = CACHE / f
        if p.exists():
            rows += [json.loads(l) for l in open(p)]
    return rows


def count(device: str = "mps"):
    """Baseline (unpruned YOLO11-m, deployed NMS/imgsz) on every candidate at conf 0.001; boxes saved per image.
    The deployed output is the subset with score >= 0.05, which gives the SPEC complexity bucket."""
    import numpy as np

    from common import BASELINE_WEIGHTS
    from fastparse.components.omniparser_v2 import YoloDetector
    from fastparse.timing import StageTimer
    from PIL import Image

    det = YoloDetector(BASELINE_WEIGHTS, device=device)
    box_dir = CACHE / "baseline"; box_dir.mkdir(parents=True, exist_ok=True)
    rows = candidates()
    todo = [r for r in rows if not (box_dir / f"{r['id']}.npz").exists()]
    print(f"{len(rows)} candidates, {len(todo)} to run on {device}")
    for k, r in enumerate(todo, 1):
        img = np.asarray(Image.open(paths.DATA / r["path"]).convert("RGB"))
        d = det.detect(img, StageTimer(), conf=0.001)
        np.savez_compressed(box_dir / f"{r['id']}.npz", boxes=d.boxes.astype(np.float32),
                            scores=d.scores.astype(np.float32), size=np.array(img.shape[:2]))
        if k % 100 == 0:
            print(f"\r{k}/{len(todo)}", end="", flush=True)
    print()
    summary = {}
    for r in rows:
        z = np.load(box_dir / f"{r['id']}.npz")
        n = int((z["scores"] >= 0.05).sum())
        summary[r["id"]] = {"n_baseline": n, "bucket": bucket(n)}
    (CACHE / "baseline_counts.json").write_text(json.dumps(summary))
    import collections
    for src in sorted({r["source"] for r in rows}):
        ids = [r["id"] for r in rows if r["source"] == src]
        ns = sorted(summary[i]["n_baseline"] for i in ids)
        print(f"{src}: {len(ids)} images, baseline boxes median {ns[len(ns)//2]}, p90 {ns[int(.9*len(ns))]}, "
              f"buckets {dict(collections.Counter(summary[i]['bucket'] for i in ids))}")


def osatlas_stats():
    """How many screenshots survive each filter, for a few minimum time gaps (no image downloads)."""
    for os_, gaps in (("windows", (0, 30, 60, 120, 300)), ("macos", (0, 15, 30, 60))):
        for g in gaps:
            print(os_, osatlas_select(os_, g)[2])


# Title-bar rule (Hunter, 2026-11-29): drop Word (a test app) and LibreOffice/Firefox; keep PowerPoint and Excel,
# whose titles name the app ("Presentation1 - PowerPoint", "Book1 - Excel"). "AutoSave" with no app name is ambiguous
# (could be Word) and is dropped.
OCR_DROP_RE = re.compile(r"LibreOffice|Firefox|Mozilla|\bWord\b")
OCR_KEEP_RE = re.compile(r"PowerPoint|\bExcel\b")


def ocr_is_test_app(text: str) -> bool:
    return bool(OCR_DROP_RE.search(text)) or ("AutoSave" in text and not OCR_KEEP_RE.search(text))


def ocr_reclassify():
    """Re-apply the title-bar rule to the saved OCR text (no OCR rerun)."""
    import collections

    out = CACHE / "ocr_app_flags.json"
    flags = json.loads(out.read_text())
    for v in flags.values():
        v["hit"] = ocr_is_test_app(v["text"])
    out.write_text(json.dumps(flags))
    hits = [v["text"] for v in flags.values() if v["hit"]]
    why = collections.Counter("Word" if re.search(r"\bWord\b", t) else "LibreOffice/Firefox" if OCR_DROP_RE.search(t)
                              else "AutoSave, no app name" for t in hits)
    print(f"{len(hits)} of {len(flags)} flagged:", dict(why))


def ocr_apps():
    """Second test-app filter: OCR the top strip (title-bar area) of every desktop candidate, because OS-Atlas's
    accessibility text covers only some elements of each screen. Flags are excluded by `split`."""
    import easyocr
    import numpy as np
    from PIL import Image

    out = CACHE / "ocr_app_flags.json"
    flags = json.loads(out.read_text()) if out.exists() else {}
    reader = easyocr.Reader(["en"], gpu=False, verbose=False)
    rows = [r for r in candidates() if r["source"] != "screenparse" and r["id"] not in flags]
    for k, r in enumerate(rows, 1):
        img = Image.open(paths.DATA / r["path"]).convert("RGB")
        w, h = img.size
        strip = np.asarray(img.crop((0, 0, w, max(40, int(0.045 * h)))))
        text = " ".join(t for _, t, _ in reader.readtext(strip))
        flags[r["id"]] = {"hit": ocr_is_test_app(text), "text": text[:300]}
        if k % 100 == 0:
            out.write_text(json.dumps(flags)); print(f"\r{k}/{len(rows)}", end="", flush=True)
    out.write_text(json.dumps(flags))
    print(f"\n{sum(v['hit'] for v in flags.values())} of {len(flags)} desktop candidates flagged")


SPLIT = {"heldout_web": 250, "heldout_desktop": 250, "train_web": 2000, "calib_prune": 256, "calib_ptq": 512,
         "train_slice": 200}
MIN_BOXES = 5  # drop near-empty pages (404s, blank pages)


def _group(r: dict) -> str:
    """Related screenshots share a group and never straddle train / held-out:
    ScreenParse by site, OS-Atlas by collection hour (one session)."""
    if r["source"] == "screenparse":
        return "web:" + _site(r["url"])
    return f"{r['source']}:{Path(r['path']).stem[:11]}"  # YYYYMMDD_HH


def _take_groups(rows, n, rng):
    """Whole groups, in random order, until n images are reached."""
    groups = {}
    for r in rows:
        groups.setdefault(_group(r), []).append(r)
    keys = sorted(groups); rng.shuffle(keys)
    out = []
    for k in keys:
        if len(out) >= n:
            break
        out += groups[k]
    return out


def split():
    import collections
    import random

    rng = random.Random(0)
    counts = json.loads((CACHE / "baseline_counts.json").read_text())
    ocr_flags = json.loads((CACHE / "ocr_app_flags.json").read_text()) if (CACHE / "ocr_app_flags.json").exists() else {}
    rows = [{**r, **counts[r["id"]]} for r in candidates()
            if counts[r["id"]]["n_baseline"] >= MIN_BOXES and not ocr_flags.get(r["id"], {}).get("hit")]
    web = [r for r in rows if r["source"] == "screenparse"]
    desk = [r for r in rows if r["source"] != "screenparse"]
    held = _take_groups(web, SPLIT["heldout_web"], rng)
    for src in ("osatlas_windows", "osatlas_macos"):  # desktop held-out split by OS in proportion to the pool
        pool = [r for r in desk if r["source"] == src]
        held += _take_groups(pool, round(SPLIT["heldout_desktop"] * len(pool) / len(desk)), rng)
    held_groups = {_group(r) for r in held}
    rest_web = [r for r in web if _group(r) not in held_groups]
    rest_desk = [r for r in desk if _group(r) not in held_groups]
    train = rng.sample(rest_web, min(SPLIT["train_web"], len(rest_web))) + rest_desk
    tw = [r for r in train if r["source"] == "screenparse"]; td = [r for r in train if r["source"] != "screenparse"]

    def half(n):  # half web, half desktop
        return rng.sample(tw, n // 2) + rng.sample(td, n - n // 2)

    lists = {"train": train, "heldout": held, "calib_prune": half(SPLIT["calib_prune"]),
             "calib_ptq": half(SPLIT["calib_ptq"]), "train_slice": half(SPLIT["train_slice"])}
    LISTS.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, rs in lists.items():
        with open(LISTS / f"{name}.tsv", "w") as fh:
            fh.write("id\tpath\tsource\tn_baseline\tbucket\n")
            for r in sorted(rs, key=lambda r: r["id"]):
                fh.write(f"{r['id']}\t{r['path']}\t{r['source']}\t{r['n_baseline']}\t{r['bucket']}\n")
        stats[name] = {"n": len(rs), "by_source": dict(collections.Counter(r["source"] for r in rs)),
                       "by_bucket": dict(collections.Counter(r["bucket"] for r in rs))}
        print(name, stats[name])
    assert not {r["id"] for r in train} & {r["id"] for r in held}
    assert not {_group(r) for r in train} & held_groups
    (LISTS / "sources.json").write_text(json.dumps({
        "screenparse": {"repo": SP_REPO, "revision": SP_REV, "meta_files": SP_META_FILES,
                        "row_groups": SP_ROW_GROUPS, "dense_prescreen": SP_DENSE},
        "osatlas": {"repo": OA_REPO, "revision": OA_REV_PIN, "test_app_regex": TEST_APP_RE.pattern,
                    "min_gap_s": {"windows": 30, "macos": 0}, "phash_max": PHASH_MAX},
        "baseline": "weights/icon_detect/model.pt (OmniParser V2), conf>=0.05, iou 0.1, imgsz 1280",
        "min_boxes": MIN_BOXES, "stats": stats}, indent=1))
    print("wrote", LISTS)


if __name__ == "__main__":
    {"sp-meta": sp_meta, "sp-images": sp_images, "osatlas-stats": osatlas_stats, "osatlas": osatlas,
     "count": count, "ocr-apps": ocr_apps, "ocr-reclassify": ocr_reclassify, "split": split}[sys.argv[1]](*sys.argv[2:])
