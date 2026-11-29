"""Add Linux and Windows desktop screenshots with dense element labels from public datasets.

    python scripts/import_desktop_datasets.py

Fills the part of the test set our own capture tools can't reach: native Linux and Windows apps.
Only the curated screenshots below are downloaded (zip members by HTTP range reads), not whole archives.
Labels come from each dataset's accessibility tree (AT-SPI on Linux, UI Automation on Windows),
mapped to FastParse types; they are drafts, like tools/capture.py's.

  OS-Atlas desktop (OS-Copilot/OS-Atlas-data, Apache-2.0): Ubuntu GNOME at 2560x1440.
  Aria-UI desktop batch 2 (Aria-UI/Aria-UI_Data, Apache-2.0): Ubuntu GNOME at 1920x1080.
  GUI-360 test split (vyokky/GUI-360, MIT): Windows 11 Word at 1040x736. Its images are one gzipped tar,
  so that part streams the archive until the chosen screenshots have passed (a few GB).

Element names become ``text`` only for roles that show their name as text (menus, tabs, labels,
links, list items, check boxes); for buttons the name is an icon label, so it goes in ``caption``.
"""
from __future__ import annotations

import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse.schema import Element, ParseResult  # noqa: E402
from tools.capture import DATA, split_for  # noqa: E402

HF = "https://huggingface.co/datasets"

# AT-SPI role -> (FastParse type, interactable, the name is visible text). Container roles are dropped.
ATSPI = {
    "push-button": ("button", True, False), "toggle-button": ("button", True, False),
    "link": ("link", True, True),
    "menu": ("menu", True, True), "menu-item": ("menu", True, True), "check-menu-item": ("menu", True, True),
    "radio-menu-item": ("menu", True, True), "page-tab": ("menu", True, True),
    "tree-item": ("menu", True, True), "list-item": ("menu", True, True),
    "check-box": ("checkbox", True, True), "radio-button": ("checkbox", True, True),
    "combo-box": ("input", True, False), "spin-button": ("input", True, False),
    "entry": ("input", True, False), "text": ("input", True, False), "password-text": ("input", True, False),
    "label": ("text", False, True), "static": ("text", False, True), "heading": ("text", False, True),
    "paragraph": ("text", False, True),
    "icon": ("icon", True, False), "image": ("image", False, False), "canvas": ("image", False, False),
    "scroll-bar": ("other", True, False), "slider": ("other", True, False),
}

OSATLAS_ZIP = f"{HF}/OS-Copilot/OS-Atlas-data/resolve/main/desktop_domain/linux_images.zip"
OSATLAS_JSON = f"{HF}/OS-Copilot/OS-Atlas-data/resolve/main/desktop_domain/linux_splited.json"
OSATLAS = {  # app -> screenshots (chosen for variety: open menus, sidebars, galleries, dialogs)
    "LibreOffice": [f"output_2024091{t}_original_screenshot.png" for t in (
        "1_171523", "1_213512", "1_213534", "1_213602", "1_213623", "1_213639", "1_213645", "1_214641",
        "2_113659", "2_113734", "2_113754", "2_114101", "2_114242", "2_114248", "2_143643", "2_143815",
        "2_143825", "2_143845", "2_145425", "2_145821", "2_150035", "2_150056", "2_150155", "2_150208",
        "2_150224", "2_150233")],
}

ARIA_ZIP = f"{HF}/Aria-UI/Aria-UI_Data/resolve/main/desktop/screenshots_fix_batch2.zip"
ARIA_JSON = f"{HF}/Aria-UI/Aria-UI_Data/resolve/main/desktop/aria_ui_desktop_fix_batch_2_with_instructions.json"
ARIA_JSON_HEAD = 6_000_000  # the chosen screenshots are all among the first records of this 719 MB file
ARIA = {
    "Firefox": ["246_341b170d-1e30-4ec0-bd0d-7f63c77f1837.png", "250_396476b2-5aee-4d7a-9b7c-8b1ec703d1d0.png",
                "250_f68a365b-20d1-45b6-87f7-89218ab8fe3a.png", "259_cb5e5490-ab41-41c9-a28d-d91a76657433.png",
                "260_c7760299-b1ce-421a-939a-aa5f2e02022c.png", "267_bc283581-6962-41aa-acec-1e13030f12eb.png",
                "270_c6a29c7a-157f-4f21-8b8f-7dccb07b45d1.png", "285_6cbaa4bd-9417-421d-a680-efc6cbb328fc.png",
                "339_2bcb6431-8f49-411a-821f-7de32773d19f.png", "378_d0fda760-e1b9-4d7a-83e8-40e4a02e7c66.png",
                "397_57d06e34-9ff5-4fe1-917b-5de76e738415.png"],
    "LibreOffice": ["440_191d87e7-d60e-4e4a-9a40-b8a9df70e77a.png", "456_9e1a4e7d-2f3c-4015-957b-2fca5ad53b4a.png",
                    "483_c37f35cf-300c-42d5-9004-242d8dcdbf7b.png", "505_63f1c6ac-cb15-4094-a5d2-509fe3106db3.png",
                    "513_cd4bb223-5cee-4b6e-b66a-de5a8ec30cb9.png", "529_c898d306-75cc-4162-b57e-f5c2074b0c50.png",
                    "544_267af50c-f62e-482a-8fb4-562de316a966.png", "552_c4ee309e-d0c4-4ebe-b48a-64dcfdbb479b.png",
                    "600_f43e7ace-b38a-4ee8-8cba-d9d3724e2566.png", "694_e3eff8f1-c122-482d-8e8b-832b13fb8c60.png",
                    "712_3f5f6191-63e2-45d9-8192-0f55d4a7dc4a.png"],
    "Ubuntu desktop": ["266_c0876355-5b0f-4ef9-9fff-c2ddd6bb9927.png"],
}


class RangeFile(io.RawIOBase):
    """Read-only seekable file over HTTP range requests, so zipfile can pull single members."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["content-length"])

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = {0: offset, 1: self.pos + offset, 2: self.size + offset}[whence]
        return self.pos

    def readinto(self, b) -> int:
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def atspi_element(role: str, name: str, bbox: list[float], roles: dict = ATSPI) -> Element | None:
    if role not in roles:
        return None
    typ, inter, shows_name = roles[role]
    name = " ".join((name or "").split()) or None
    x1, y1, x2, y2 = (min(max(v, 0.0), 1.0) for v in bbox)
    if x2 <= x1 or y2 <= y1:
        return None
    return Element(id=0, type=typ, bbox=[x1, y1, x2, y2], interactable=inter,
                   text=name if shows_name else None, caption=None if shows_name else name,
                   source=f"{'atspi' if roles is ATSPI else 'uia'}:{role}")


GUI360_TAR = f"{HF}/vyokky/GUI-360/resolve/main/test/image.tar.gz"
GUI360_DATA = f"{HF}/vyokky/GUI-360/resolve/main/test/data/word/in_app/success"
GUI360 = {"Word": ["word_1_105", "word_1_11", "word_1_161", "word_1_175", "word_1_1", "word_1_219", "word_1_22",
                   "word_1_65", "word_1_95", "word_2_118", "word_2_147", "word_2_161", "word_2_2"]}
# UI Automation control type -> (FastParse type, interactable, the name is visible text). Others are dropped.
UIA = {
    "Button": ("button", True, False), "SplitButton": ("button", True, False),
    "MenuItem": ("menu", True, True), "TabItem": ("menu", True, True), "ListItem": ("menu", True, True),
    "TreeItem": ("menu", True, True), "Hyperlink": ("link", True, True),
    "CheckBox": ("checkbox", True, True), "RadioButton": ("checkbox", True, True),
    "Edit": ("input", True, False), "ComboBox": ("input", True, False), "Spinner": ("input", True, False),
    "Text": ("text", False, True), "Image": ("image", False, False),
    "ScrollBar": ("other", True, False), "Slider": ("other", True, False),
}


def zip_members(url: str) -> tuple[zipfile.ZipFile, dict[str, zipfile.ZipInfo]]:
    z = zipfile.ZipFile(RangeFile(url))
    members = {}
    for info in z.infolist():  # some zips repeat a name; the first copy is used
        members.setdefault(info.filename.rsplit("/", 1)[-1], info)
    return z, members


def osatlas_id(f: str) -> str:
    return f"osatlas_{f.split('_original')[0].removeprefix('output_')}"


def osatlas(done: set[str]) -> list[tuple[str, str, Image.Image, list[Element], dict]]:
    wanted = {f: app for app, files in OSATLAS.items() for f in files if osatlas_id(f) not in done}
    if not wanted:
        return []
    with urllib.request.urlopen(OSATLAS_JSON) as r:
        records = json.load(r)
    raw: dict[str, dict[str, dict]] = {f: {} for f in wanted}
    for rec in records:  # one screenshot is split over several records, with repeats
        if rec["img_filename"] in raw:
            for e in rec["elements"]:
                raw[rec["img_filename"]][json.dumps(e, sort_keys=True)] = e
    z, members = zip_members(OSATLAS_ZIP)
    out = []
    for f, app in wanted.items():
        img = Image.open(io.BytesIO(z.read(members[f]))).convert("RGB")
        els = [e for e in (atspi_element(r["data_type"], r["instruction"], r["bbox"]) for r in raw[f].values()) if e]
        out.append((osatlas_id(f), app, img, els,
                    {"dataset": "OS-Copilot/OS-Atlas-data", "file": f, "os": "Ubuntu", "license": "apache-2.0"}))
    return out


def aria(done: set[str]) -> list[tuple[str, str, Image.Image, list[Element], dict]]:
    wanted = {f: app for app, files in ARIA.items() for f in files if f"ariaui_{f.split('-')[0]}" not in done}
    if not wanted:
        return []
    req = urllib.request.Request(ARIA_JSON, headers={"Range": f"bytes=0-{ARIA_JSON_HEAD}"})
    with urllib.request.urlopen(req) as r:
        head = r.read().decode("utf-8", "ignore")
    records, dec, i = {}, json.JSONDecoder(), head.index("[") + 1
    while True:  # whole records from the truncated array
        while head[i] in " ,\n":
            i += 1
        try:
            rec, i = dec.raw_decode(head, i)
        except json.JSONDecodeError:
            break
        records[rec["img_file"]] = rec
    z, members = zip_members(ARIA_ZIP)
    out = []
    for f, app in wanted.items():
        img = Image.open(io.BytesIO(z.read(members[f]))).convert("RGB")
        els = []
        for e in records[f]["elements"]:
            pos, size = e.get("position (top-left x&y)"), e.get("size (w&h)")
            if not pos or not size:
                continue
            text = e.get("text") if e.get("text") not in (None, "", '""') else e.get("name")
            w, h = img.size
            bbox = [pos[0] / w, pos[1] / h, (pos[0] + size[0]) / w, (pos[1] + size[1]) / h]
            el = atspi_element(e.get("tag", ""), text, bbox)
            if el:
                els.append(el)
        out.append((f"ariaui_{f.split('-')[0]}", app, img, els,
                    {"dataset": "Aria-UI/Aria-UI_Data", "file": f, "os": "Ubuntu", "license": "apache-2.0"}))
    return out


def gui360(done: set[str]) -> list[tuple[str, str, Image.Image, list[Element], dict]]:
    import tarfile

    wanted = {run: app for app, runs in GUI360.items() for run in runs if f"gui360_{run}" not in done}
    if not wanted:
        return []
    images = {}
    with urllib.request.urlopen(GUI360_TAR) as r, tarfile.open(fileobj=r, mode="r|gz") as tar:
        for m in tar:
            parts = m.name.split("/")  # image/word/in_app/success/<run>/action_step1.png
            if len(parts) == 6 and parts[4] in wanted and parts[5] == "action_step1.png":
                images[parts[4]] = Image.open(io.BytesIO(tar.extractfile(m).read())).convert("RGB")
                if len(images) == len(wanted):
                    break
    out = []
    for run, app in wanted.items():
        with urllib.request.urlopen(f"{GUI360_DATA}/{run}.jsonl") as r:
            step = next(json.loads(line) for line in r if json.loads(line)["step_id"] == 1)
        img = images[run]
        els = []
        # Boxes are in screen coordinates; the screenshot starts at the window, which a maximized window
        # puts at (-8, -8).
        win = step["step"]["ui_tree"]["rectangle"]
        for c in step["step"]["control_infos"]["uia_controls_info"]:  # not the vision-model "grounding" boxes
            x1, y1, x2, y2 = (v - win["left" if i % 2 == 0 else "top"] for i, v in enumerate(c["control_rect"]))
            el = atspi_element(c["control_type"], c.get("control_text"),
                               [x1 / img.width, y1 / img.height, x2 / img.width, y2 / img.height], UIA)
            if el:
                els.append(el)
        out.append((f"gui360_{run}", app, img, els,
                    {"dataset": "vyokky/GUI-360", "file": f"test/word/in_app/success/{run}", "os": "Windows 11",
                     "license": "mit"}))
    return out


def main() -> None:
    manifest_path = DATA / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    done = {e["id"] for e in manifest["images"]}
    (DATA / "screens" / "desktop").mkdir(parents=True, exist_ok=True)
    for sid, app, img, els, meta in osatlas(done) + aria(done) + gui360(done):
        for i, e in enumerate(els):
            e.id = i
        img_rel, label_rel = f"screens/desktop/{sid}.png", f"labels/desktop/{sid}.json"
        img.save(DATA / img_rel)
        label = ParseResult(elements=els, width=img.width, height=img.height, image=img_rel,
                            meta={"app": app, "scale": 1, "label_source": "a11y", **meta})
        label.validate()
        label.save(DATA / label_rel)
        manifest["images"].append({"id": sid, "image": img_rel, "label": label_rel, "split": split_for(app),
                                   "app": app, "scale": 1, "source": meta["dataset"].split("/")[1].lower()})
        print(f"{sid:40s} {app:14s} {len(els):4d} elements")
    manifest_path.write_text(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
