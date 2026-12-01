"""tools/view_parses.py: each part is judged by the right rule, the merge is traced, the page is written."""
import json
import re

import pytest
from PIL import Image

from fastparse.eval import metrics
from fastparse.schema import Element, ParseResult
from tools import view_parses

SEND = [0.10, 0.10, 0.30, 0.20]
CANCEL = [0.40, 0.10, 0.60, 0.20]
TITLE = [0.10, 0.50, 0.30, 0.60]
ICON = [0.80, 0.80, 0.90, 0.90]
PASTE_TEXT = [0.40, 0.60, 0.50, 0.65]   # the label covers only the word
PASTE_BUTTON = [0.38, 0.30, 0.52, 0.66]  # the detector box covers icon + word; its center is above the word
CAP_BOX = [0.79, 0.79, 0.91, 0.91]
BIG = [0.05, 0.05, 0.35, 0.25]           # contains the Send box -> dropped by the merge
TINY = [0.0, 0.0, 0.05, 0.05]


@pytest.fixture
def split(tmp_path):
    (tmp_path / "screens").mkdir()
    Image.new("RGB", (200, 100), "white").save(tmp_path / "screens" / "s1.png")
    label = ParseResult(width=200, height=100, elements=[
        Element(0, "button", SEND, True, text="Send"),
        Element(1, "button", CANCEL, True, text="Cancel"),
        Element(2, "text", TITLE, False, text="Inbox"),
        Element(3, "icon", ICON, True, caption="settings"),
        Element(4, "button", PASTE_TEXT, True, text="Paste")])
    label.save(tmp_path / "labels" / "s1.json")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"id": "s1", "image": "screens/s1.png", "label": "labels/s1.json",
                                                "split": "test", "app": "Mail", "source": "web"}]}))
    # OCR: Send right, Cancel misread, Inbox missed, a stray "x", Paste right.
    # Merge: Cancal and x stay text; Send and Paste move onto detector boxes; BIG is dropped.
    pred = ParseResult(width=200, height=100, timings_ms={"total": 900.0, "ocr": 700.0, "detector": 50.0}, elements=[
        Element(0, "text", CANCEL, False, text="Cancal", source="ocr"),
        Element(1, "text", TINY, False, text="x", source="ocr"),
        Element(2, "icon", SEND, True, text="Send", source="detector+ocr"),
        Element(3, "icon", PASTE_BUTTON, True, text="Paste", source="detector+ocr"),
        Element(4, "icon", CAP_BOX, True, caption="a gear icon", source="detector+caption")],
        meta={"pipeline": "fake", "stages": {
            "ocr": [{"bbox": SEND, "text": "Send", "score": 0.99}, {"bbox": CANCEL, "text": "Cancal", "score": 0.8},
                    {"bbox": TINY, "text": "x", "score": 0.5}, {"bbox": PASTE_TEXT, "text": "Paste", "score": 0.9}],
            "detector": {"boxes": [SEND, PASTE_BUTTON, CAP_BOX, BIG], "scores": [0.9, 0.8, 0.4, 0.3]},
            "captioned": [4], "merge_iou": 0.1}})
    pred.save(tmp_path / "run" / "parses" / "s1.json")
    return tmp_path, manifest


def _payload(html: str) -> dict:
    return json.loads(re.search(r'<script id="data" type="application/json">(.*?)</script>', html, re.S).group(1))


def _screen(split, name="viewer.html"):
    tmp, manifest = split
    out = tmp / "run" / name
    view_parses.build(tmp / "run" / "parses", "test", out, manifest)
    (s,) = _payload(out.read_text())["screens"]
    return s


def test_ocr_judged_before_merge(split):
    s = _screen(split)
    st = {k: v["status"] for k, v in s["ocr"]["labels"].items()}
    assert st == {"0": "found", "1": "misread", "2": "missed", "4": "found"}
    assert [o["on_text"] for o in s["ocr"]["items"]] == [True, True, False, True]
    assert s["ocr"]["stats"]["text_found"] == 3 and s["ocr"]["stats"]["on_no_label"] == 1
    assert s["img"] == "../screens/s1.png"  # relative to the HTML file


def test_detector_vs_interactables(split):
    s = _screen(split)
    d = s["detector"]
    assert [b["label"] for b in d["boxes"]] == [0, None, 3, None]
    assert d["missed"] == [1, 4]
    assert d["stats"]["recall"] == pytest.approx(0.5) and d["stats"]["precision"] == pytest.approx(0.5)
    assert d["stats"]["ms"] == {"detector": 50}


def test_merge_is_traced(split):
    s = _screen(split)
    assert [(o["merge"], o["final"]) for o in s["ocr"]["items"]] == [("moved", 2), ("kept", 0), ("kept", 1), ("moved", 3)]
    final = {f["id"]: f for f in s["merge"]["final"]}
    assert final[2]["from_ocr"] == [0] and final[3]["from_ocr"] == [3]
    boxes = s["detector"]["boxes"]
    assert [b["merge"] for b in boxes] == ["kept", "kept", "kept", "dropped"]
    assert boxes[3]["reason"] == "overlaps a smaller detector box"
    # Paste was read right and moved onto a detector box whose center is outside the label; the box holds
    # the label, so the contained rule credits it (the strict center rule called it lost in merge).
    post = s["merge"]["labels"]
    assert post["4"]["status"] == "found" and post["4"]["hyp"] == "Paste"
    assert post["2"]["status"] == "missed"  # OCR never read it: stays a plain miss
    m = s["merge"]["stats"]
    assert (m["text_kept"], m["text_moved"], m["lost_in_merge"], m["det_dropped"]) == (2, 2, 0, 1)


def test_merge_numbers_are_the_evals(split):
    tmp, _ = split
    s = _screen(split)
    label, pred = ParseResult.load(tmp / "labels" / "s1.json"), ParseResult.load(tmp / "run" / "parses" / "s1.json")
    ev = metrics.ocr_metrics([(label, pred)])
    assert s["merge"]["stats"]["CER"] == pytest.approx(ev["CER_contained"], abs=1e-4)  # the viewer shows contained
    assert s["merge"]["stats"]["text_recall"] == pytest.approx(ev["text_recall_contained"], abs=1e-4)
    assert s["merge"]["stats"]["CER_strict"] == pytest.approx(ev["CER"], abs=1e-4)
    assert s["merge"]["stats"]["text_recall_strict"] == pytest.approx(ev["text_recall"], abs=1e-4)
    assert s["merge"]["stats"]["CER_contained"] == pytest.approx(ev["CER_contained"], abs=1e-4)
    assert s["merge"]["stats"]["text_recall_contained"] == pytest.approx(ev["text_recall_contained"], abs=1e-4)
    assert s["merge"]["stats"]["pred_chars_unused"] == ev["pred_chars_unused"]


def test_captions_paired_with_labels(split):
    (c,) = _screen(split)["caption"]["items"]
    assert c["caption"] == "a gear icon" and c["labels"] == [{"id": 3, "type": "icon", "name": "settings"}]


def test_labels_only_and_escaping(split):
    tmp, manifest = split
    lab = ParseResult.load(tmp / "labels" / "s1.json")
    lab.elements[2].text = "</script><b>x"
    lab.save(tmp / "labels" / "s1.json")
    out = tmp / "labels.html"
    data = view_parses.build(None, "test", out, manifest)
    html = out.read_text()
    assert "</script><b>" not in html  # label text can't close the data block
    (s,) = _payload(html)["screens"]
    assert not data["has_pred"] and s["stats"] == {"labels": 5, "text_labels": 4, "interactables": 4}
    assert s["truth"][2]["text"] == "</script><b>x"


def test_old_parse_without_stages_and_combined_runs(split):
    tmp, manifest = split
    p = tmp / "run" / "parses" / "s1.json"
    pred = ParseResult.load(p)
    pred.meta.pop("stages")
    pred.save(tmp / "old" / "parses" / "s1.json")
    out = tmp / "v.html"
    # The first directory wins for an id both have; the old run here has no stages recorded.
    view_parses.build([tmp / "old" / "parses", tmp / "run" / "parses"], "test", out, manifest)
    (s,) = _payload(out.read_text())["screens"]
    assert not s["merge"]["stats"]["stages_recorded"]
    assert len(s["ocr"]["items"]) == 2 and len(s["detector"]["boxes"]) == 3


def test_label_proposals_tab_and_apply(split, tmp_path):
    """Proposals reach the page with before/after OCR scores, and the fix tool applies each op."""
    import numpy as np

    from tools.apply_label_fixes import apply

    tmp, manifest = split
    props = {"categories": {"hidden_name": {"title": "t", "explain": "e"}}, "screens": {"s1": [
        {"cid": "s1#0", "op": "delete", "id": 2, "category": "collapsed_box", "reason": "r",
         "was": {"type": "text", "inter": False, "text": "Inbox", "caption": None, "bbox": TITLE}},
        {"cid": "s1#1", "op": "to_caption", "id": 0, "category": "hidden_name", "reason": "r",
         "was": {"type": "button", "inter": True, "text": "Send", "caption": None, "bbox": SEND}}]}}
    pp = tmp / "props.json"
    pp.write_text(json.dumps(props))
    out = tmp / "run" / "v.html"
    view_parses.build(tmp / "run" / "parses", "test", out, manifest, proposals=pp)
    data = _payload(out.read_text())
    (s,) = data["screens"]
    assert data["fix_categories"] and [c["cid"] for c in s["fixes"]["changes"]] == ["s1#0", "s1#1"]
    sc = s["fixes"]["score"]
    assert sc["ocr_fixed"] != sc["ocr_now"]  # dropping the missed "Inbox" and the found "Send" changes CER

    label = ParseResult.load(tmp / "labels" / "s1.json")
    img = np.zeros((100, 200, 3), np.uint8)
    r = apply(label, {"verdict": "fix", "delete": [2], "to_caption": [0], "retext": {"1": "Cancel!"},
                      "add": [{"type": "text", "interactable": False, "text": "New", "bbox_px": [10, 80, 40, 90]}]}, img)
    els = {e.text or e.caption: e for e in label.elements}
    assert r["deleted"] == 1 and r["to_caption"] == 1 and r["added"] == 1
    assert els["Send"].text is None and els["Send"].caption == "Send"
    assert "Inbox" not in els and "Cancel!" in els and els["New"].text == "New"
    assert [e.id for e in label.elements] == list(range(len(label.elements)))  # renumbered


def test_type_box_and_caption_ops(split, tmp_path):
    """Round-7 ops: change type / interactable, move a box, change a caption, add at an exact box."""
    import numpy as np

    from tools.apply_label_fixes import apply

    tmp, manifest = split
    was = {"type": "button", "inter": True, "text": "Send", "caption": None, "bbox": SEND}
    props = {"round": "review7", "categories": {"wrong_type": {"title": "t", "explain": "e"}}, "screens": {"s1": [
        {"cid": "r7:s1#0", "op": "retype", "id": 0, "type": "icon", "inter": False, "category": "wrong_type", "reason": "r", "was": was},
        {"cid": "r7:s1#1", "op": "rebox", "id": 0, "bbox": [0.1, 0.1, 0.2, 0.2], "category": "wrong_type", "reason": "r", "was": was},
        {"cid": "r7:s1#2", "op": "recaption", "id": 0, "caption": "send", "category": "wrong_type", "reason": "r", "was": was},
        {"cid": "r7:s1#3", "op": "add", "type": "icon", "inter": True, "caption": "power", "bbox": [0.5, 0.5, 0.6, 0.6],
         "snap": False, "category": "wrong_type", "reason": "r"}]}}
    pp = tmp / "props7.json"
    pp.write_text(json.dumps(props))
    out = tmp / "run" / "v7.html"
    view_parses.build(tmp / "run" / "parses", "test", out, manifest, proposals=pp)
    data = _payload(out.read_text())
    assert data["fix_round"] == "review7" and len(data["screens"][0]["fixes"]["changes"]) == 4
    assert "score" in data["screens"][0]["fixes"]  # every op applied to a copy of the labels without error

    label = ParseResult.load(tmp / "labels" / "s1.json")
    n = len(label.elements)
    img = np.full((100, 200, 3), 255, np.uint8)
    img[52:58, 104:110] = 0  # a glyph smaller than the box being added
    r = apply(label, {"verdict": "fix", "retype": {"0": {"type": "icon", "interactable": False}},
                      "rebox": {"0": [20, 10, 40, 20]}, "recaption": {"0": "send"},
                      "add": [{"type": "icon", "interactable": True, "caption": "power", "bbox_px": [100, 50, 120, 60], "snap": False},
                              {"type": "icon", "interactable": True, "caption": "snapped", "bbox_px": [100, 50, 120, 60]}]}, img)
    e = label.elements[0]
    assert (e.type, e.interactable, e.caption) == ("icon", False, "send") and e.bbox == [0.1, 0.1, 0.2, 0.2]
    exact, snapped = label.elements[n], label.elements[n + 1]
    assert exact.bbox == [0.5, 0.5, 0.6, 0.6] and snapped.bbox == [0.52, 0.52, 0.55, 0.58]
    assert r["retyped"] == r["reboxed"] == r["recaptioned"] == 1 and r["added"] == 2


def test_reused_round_name_is_refused(split):
    """apply_label_fixes.py skips a label that already has the round's key, so approved fixes would be lost."""
    tmp, manifest = split
    path = tmp / "labels" / "s1.json"
    label = ParseResult.load(path)
    label.meta["review9"] = ["an earlier hand edit"]
    label.save(path)
    was = {"type": "button", "inter": True, "text": "Send", "caption": None, "bbox": SEND}
    pp = tmp / "props9.json"
    pp.write_text(json.dumps({"round": "review9", "categories": {"c": {"title": "t", "explain": "e"}}, "screens": {
        "s1": [{"cid": "r9:s1#0", "op": "delete", "id": 0, "category": "c", "reason": "r", "was": was}]}}))
    with pytest.raises(SystemExit, match="review9"):
        view_parses.build(tmp / "run" / "parses", "test", tmp / "run" / "v9.html", manifest, proposals=pp)
