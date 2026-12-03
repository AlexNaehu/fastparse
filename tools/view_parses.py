"""Build a local HTML page for going through screenshots, organized by pipeline part.

    # parses from a full-pipeline run (each parse records the OCR and detector output before the merge)
    python -m fastparse.eval.run --pipeline omniparser_v2 --split test --tasks ocr --save-parses
    python tools/view_parses.py --parses results/<run>/parses          # -> results/<run>/viewer.html
    python tools/view_parses.py --parses runA/parses --parses runB/parses   # combine runs (later fill gaps)

    python tools/view_parses.py --split test                           # labels only (label review)
    python tools/view_parses.py --parses ... --proposals data/labels/review2_proposed.json   # + Labels tab

With --proposals, a Labels tab shows each proposed label change on the screenshot, grouped by category,
to approve or reject; the page saves decisions in the browser and downloads the approved ones as a
fixes file for tools/apply_label_fixes.py.

    fastparse-ocr-bench --split test --labels baseline ...             # also writes results/ocr_bench/<run>/parses
    python tools/view_parses.py --parses results/ocr_bench/<run>/parses --serve   # compared against the baseline
    python tools/view_parses.py --serve                                # browse every run under results/ (picker)
    python tools/view_parses.py --parses ... --serve                   # live: refresh the page to rebuild

Open the HTML file in a browser (no server needed), or use --serve so edits to labels, parses or
parse_viewer.html show up on refresh. Each part is judged against the true labels it
should match:

- Detector (YOLO) vs. labeled interactables, IoU >= 0.5 greedy matching (as the eval).
- OCR, before the merge, vs. labeled text, with the eval's contained rule applied to OCR's own output.
- Florence-2 captions vs. the labels under each captioned box.
- Merge -> final output: which OCR text stayed text, which moved onto a detector box, which detector
  boxes were dropped and why, and text read before the merge but missed after it.
  The end-to-end numbers here are exactly the eval's CER_contained and text_recall_contained; text is
  scored with metrics.match_text_contained, so a box holding a labeled line counts for it. The strict
  center rule's numbers are kept in the data as *_strict.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fastparse import paths  # noqa: E402
from fastparse.eval import metrics  # noqa: E402
from fastparse.eval.data import Sample, load_samples  # noqa: E402
from fastparse.schema import Element, ParseResult  # noqa: E402
from tools.draw_labels import COLORS  # noqa: E402

TEMPLATE = Path(__file__).with_name("parse_viewer.html")
SAME_BOX = 1e-4  # stage boxes are stored rounded to 5 decimals


def _r(box) -> list[float]:
    return [round(float(v), 5) for v in box]


def _edits(ref: str, hyp: str) -> int:
    from rapidfuzz.distance import Levenshtein

    return Levenshtein.distance(ref, hyp)


def _area(b) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b) -> float:
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _inside(a, b) -> float:
    """Share of box a that lies inside box b (remove_overlap_new's is_inside uses > 0.8)."""
    return _inter(a, b) / _area(a) if _area(a) > 0 else 0.0


def _merge_iou(a, b) -> float:
    """remove_overlap_new's IoU: max of IoU and each box's share inside the other."""
    i = _inter(a, b)
    u = _area(a) + _area(b) - i + 1e-6
    if _area(a) <= 0 or _area(b) <= 0:
        return i / u
    return max(i / u, i / _area(a), i / _area(b))


def _same(a, b) -> bool:
    return max(abs(x - y) for x, y in zip(a, b)) <= SAME_BOX


def _merge_iou_of(pipeline: str | None) -> float:
    """Merge IoU for parses saved before Pipeline.parse recorded it: read it off the registered pipeline."""
    import inspect
    import re

    from fastparse.pipeline import PIPELINES

    fn = PIPELINES.get(pipeline or "")
    hit = re.search(r"merge_iou=([0-9.]+)", inspect.getsource(fn)) if fn else None
    return float(hit.group(1)) if hit else 0.1  # Pipeline's default


def _stages(pred: ParseResult) -> tuple[list[dict], dict, float, bool]:
    """OCR items, detector boxes and merge IoU recorded by Pipeline.parse; older parses fall back."""
    st = pred.meta.get("stages")
    if st:
        iou = st.get("merge_iou") or _merge_iou_of(pred.meta.get("pipeline"))
        return st["ocr"], st["detector"], iou, True
    ocr = [{"bbox": e.bbox, "text": e.text, "score": e.score} for e in pred.elements if e.source == "ocr"]
    det = [e for e in pred.elements if e.source and e.source.startswith("detector")]
    return ocr, {"boxes": [e.bbox for e in det], "scores": [1.0] * len(det)}, _merge_iou_of(pred.meta.get("pipeline")), False


def _text_status(label: ParseResult, pred: ParseResult) -> tuple[dict[int, dict], dict]:
    """Per labeled text element: found / misread / missed under the contained rule
    (metrics.match_text_contained), plus totals. CER / text_recall / text_found are the contained numbers;
    the strict center rule's (metrics.match_text_elements) are kept as *_strict."""
    out, chars, edits, found = {}, 0, 0, 0
    contained, unused, pred_chars = metrics.match_text_contained(label, pred)
    for g, ok, hyp in contained:
        ref = metrics._norm(g.text)
        d = _edits(ref, hyp)
        out[g.id] = {"status": "missed" if not ok else ("found" if d == 0 else "misread"),
                     "hyp": hyp, "cer": round(d / max(len(ref), 1), 3)}
        chars += len(ref); edits += d; found += bool(ok)
    s_edits = s_found = 0
    for g, inside, hyp in metrics.match_text_elements(label, pred):
        s_edits += _edits(metrics._norm(g.text), hyp); s_found += bool(inside)
    n = len(out)
    cer = round(edits / max(chars, 1), 4) if n else None
    recall = round(found / max(n, 1), 4) if n else None
    return out, {"CER": cer, "text_recall": recall, "text_found": found, "text_labels": n,
                 "CER_contained": cer, "text_recall_contained": recall, "text_found_contained": found,
                 "CER_strict": round(s_edits / max(chars, 1), 4) if n else None,
                 "text_recall_strict": round(s_found / max(n, 1), 4) if n else None, "text_found_strict": s_found,
                 "pred_chars": pred_chars, "pred_chars_unused": unused,
                 "chars": chars, "edits": edits, "edits_contained": edits, "edits_strict": s_edits}  # raw counts for _summary


def screen_payload(s: Sample, label: ParseResult, pred: ParseResult | None, out_dir: Path) -> dict:
    truth = [{"id": e.id, "type": e.type, "bbox": _r(e.bbox), "inter": e.interactable, "text": e.text,
              "caption": e.caption, "is_text": bool(e.text and metrics._norm(e.text))} for e in label.elements]
    item = {"id": s.id, "app": s.app, "complexity": s.complexity, "source": s.source,
            "img": os.path.relpath(s.image_path, out_dir), "w": label.width, "h": label.height,
            "truth": truth, "has_pred": pred is not None}
    if pred is None:
        item["stats"] = {"labels": len(truth), "text_labels": sum(t["is_text"] for t in truth),
                         "interactables": sum(t["inter"] for t in truth)}
        return item

    ocr_raw, det_raw, merge_iou, recorded = _stages(pred)
    final = [{"id": e.id, "type": e.type, "bbox": _r(e.bbox), "text": e.text, "caption": e.caption,
              "source": e.source, "from_ocr": []} for e in pred.elements]
    t = pred.timings_ms
    ms = lambda *keys: {k: round(t[k]) for k in keys if k in t}  # noqa: E731

    # ---------------------------------------------------------------- OCR, before the merge
    ocr = [{"i": i, "bbox": _r(o["bbox"]), "text": o["text"], "score": o.get("score")} for i, o in enumerate(ocr_raw)]
    ocr_parse = ParseResult(elements=[Element(i, "text", o["bbox"], False, text=o["text"]) for i, o in enumerate(ocr)],
                            width=label.width, height=label.height)
    pre, pre_tot = _text_status(label, ocr_parse)
    text_boxes = np.array([t_["bbox"] for t_ in truth if t_["is_text"]], dtype=np.float64).reshape(-1, 4)
    for o in ocr:
        b = o["bbox"]
        o["on_text"] = bool(metrics._centers_inside(np.array([[(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]]), text_boxes).any())
    item["ocr"] = {"items": ocr, "labels": pre,
                   "stats": {**pre_tot, "boxes": len(ocr), "on_no_label": sum(not o["on_text"] for o in ocr),
                             "ms": ms("ocr", "ocr.det", "ocr.rec")}}

    # ---------------------------------------------------------------- detector
    inter = [t_ for t_ in truth if t_["inter"]]
    dboxes = np.asarray(det_raw["boxes"], dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(det_raw["scores"], dtype=np.float64)
    gboxes = np.array([g["bbox"] for g in inter], dtype=np.float64).reshape(-1, 4)
    m = metrics.greedy_match(gboxes, dboxes, scores)
    n_contained = int((metrics.contained_match(gboxes, dboxes, scores) >= 0).sum())
    n_click = int((metrics.click_match(gboxes, dboxes) >= 0).sum())
    match_of = {int(j): g["id"] for g, j in zip(inter, m) if j >= 0}
    det = [{"i": k, "bbox": _r(b), "score": round(float(sc), 3), "label": match_of.get(k)}
           for k, (b, sc) in enumerate(zip(dboxes, scores))]
    missed = [g["id"] for g, j in zip(inter, m) if j < 0]
    item["detector"] = {"boxes": det, "missed": missed, "stats": {
        "recall": round(len(match_of) / len(inter), 4) if inter else None,
        "precision": round(len(match_of) / len(det), 4) if det else None,
        "interactables": len(inter), "boxes": len(det), "matched": len(match_of), "ms": ms("detector"),
        "recall_contained": round(n_contained / len(inter), 4) if inter else None, "matched_contained": n_contained,
        "recall_click": round(n_click / len(inter), 4) if inter else None, "matched_click": n_click}}

    # ---------------------------------------------------------------- merge tracing
    final_det = [f for f in final if f["source"] and f["source"].startswith("detector")]
    for o in ocr:
        if any(f["source"] == "ocr" and _same(f["bbox"], o["bbox"]) for f in final):
            o["merge"], o["final"] = "kept", next(f["id"] for f in final if f["source"] == "ocr" and _same(f["bbox"], o["bbox"]))
            continue
        hosts = sorted(((_inside(o["bbox"], f["bbox"]), f) for f in final if f["source"] == "detector+ocr"),
                       key=lambda x: -x[0])
        if hosts and hosts[0][0] > 0.8:
            o["merge"], o["final"] = "moved", hosts[0][1]["id"]
            hosts[0][1]["from_ocr"].append(o["i"])
        else:
            o["merge"], o["final"] = "gone", None  # zero-area box, dropped before the merge
    for d in det:
        f = next((f for f in final_det if _same(f["bbox"], d["bbox"])), None)
        if f is not None:
            d["merge"], d["final"] = "kept", f["id"]
            continue
        d["merge"], d["final"] = "dropped", None
        b = d["bbox"]
        if any(e is not d and _merge_iou(b, e["bbox"]) > merge_iou and _area(b) > _area(e["bbox"]) for e in det):
            d["reason"] = "overlaps a smaller detector box"
        elif any(_inside(b, o["bbox"]) > 0.8 for o in ocr):
            d["reason"] = "inside an OCR text box"
        else:
            d["reason"] = "zero-area box"
    post, post_tot = _text_status(label, pred)
    lost = 0
    for gid, st in post.items():
        if st["status"] == "missed" and pre.get(gid, {}).get("status") in ("found", "misread"):
            st["status"] = "lost_in_merge"; st["pre_hyp"] = pre[gid]["hyp"]; lost += 1
    item["merge"] = {"final": final, "labels": post, "stats": {
        **post_tot, "final_elements": len(final), "text_kept": sum(o["merge"] == "kept" for o in ocr),
        "text_moved": sum(o["merge"] == "moved" for o in ocr), "lost_in_merge": lost,
        "det_dropped": sum(d["merge"] == "dropped" for d in det), "merge_iou": merge_iou,
        "stages_recorded": recorded, "ms": ms("merge", "total")}}

    # ---------------------------------------------------------------- Florence-2 captions
    caps = []
    for f in final:
        if f["source"] != "detector+caption":
            continue
        b = f["bbox"]
        under = []
        for t_ in truth:
            tb = t_["bbox"]
            c_in = b[0] <= (tb[0] + tb[2]) / 2 <= b[2] and b[1] <= (tb[1] + tb[3]) / 2 <= b[3]
            b_in = tb[0] <= (b[0] + b[2]) / 2 <= tb[2] and tb[1] <= (b[1] + b[3]) / 2 <= tb[3]
            if c_in or b_in:
                under.append((_merge_iou(b, tb), t_))
        under.sort(key=lambda x: -x[0])
        caps.append({"final": f["id"], "bbox": b, "caption": f["caption"],
                     "labels": [{"id": t_["id"], "type": t_["type"], "name": t_["text"] or t_["caption"]}
                                for _, t_ in under[:3]]})
    item["caption"] = {"items": caps, "stats": {
        "captioned": len(caps), "on_label": sum(bool(c["labels"]) for c in caps), "ms": ms("caption")}}
    return item


def fixes_payload(s: Sample, label: ParseResult, pred: ParseResult | None, changes: list[dict]) -> dict:
    """Proposed label changes for one screenshot, plus OCR scores now vs. with all of them applied."""
    import copy

    from PIL import Image

    from tools.apply_label_fixes import apply

    out = {"changes": changes}
    if pred is None or not changes:
        return out
    w, h = label.width, label.height
    fix = {"verdict": "fix", "delete": [], "retext": {}, "to_caption": [], "recaption": {}, "retype": {}, "rebox": {},
           "add": []}
    px = lambda b: [round(b[0] * w), round(b[1] * h), round(b[2] * w), round(b[3] * h)]  # noqa: E731
    for c in changes:  # the same mapping as exportFixes() in parse_viewer.html
        if c["op"] in ("delete", "to_caption"):
            fix[c["op"]].append(c["id"])
        elif c["op"] in ("retext", "recaption"):
            fix[c["op"]][str(c["id"])] = c["text" if c["op"] == "retext" else "caption"]
        elif c["op"] == "retype":
            fix["retype"].setdefault(str(c["id"]), {}).update(
                {k2: c[k1] for k1, k2 in (("type", "type"), ("inter", "interactable")) if k1 in c})
        elif c["op"] == "rebox":
            fix["rebox"][str(c["id"])] = px(c["bbox"])
        elif c["op"] == "add":
            fix["add"].append({"type": c.get("type", "text"), "interactable": c.get("inter", False),
                               "text": c.get("text"), "caption": c.get("caption"), "bbox_px": px(c["bbox"]),
                               **({"snap": False} if c.get("snap") is False else {})})
    fixed = copy.deepcopy(label)
    apply(fixed, fix, np.asarray(Image.open(s.image_path).convert("RGB")))
    ocr_raw, _, _, _ = _stages(pred)
    ocr = ParseResult([Element(i, "text", o["bbox"], False, text=o["text"]) for i, o in enumerate(ocr_raw)], w, h)
    score = lambda lab, p: round(metrics.ocr_metrics([(lab, p)])["CER"], 4)  # noqa: E731
    out["score"] = {"ocr_now": score(label, ocr), "ocr_fixed": score(fixed, ocr),
                    "e2e_now": score(label, pred), "e2e_fixed": score(fixed, pred)}
    return out


def _summary(screens: list[dict]) -> dict | None:
    """Whole-split score for each pipeline step, micro-averaged over every screen (as the eval does)."""
    ss = [s for s in screens if s.get("has_pred")]
    if not ss:
        return None
    tot = lambda part, k: sum(s[part]["stats"].get(k) or 0 for s in ss)  # noqa: E731
    rate = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    mean_ms = lambda part, k: round(sum(s[part]["stats"]["ms"].get(k, 0) for s in ss) / len(ss))  # noqa: E731
    ocr_chars, e2e_chars = tot("ocr", "chars"), tot("merge", "chars")
    d_matched, c_on = tot("detector", "matched"), tot("caption", "on_label")
    return {
        "screens": len(ss),
        "detector": {"recall": rate(d_matched, tot("detector", "interactables")),
                     "precision": rate(d_matched, tot("detector", "boxes")), "matched": d_matched,
                     "interactables": tot("detector", "interactables"), "boxes": tot("detector", "boxes"),
                     "recall_contained": rate(tot("detector", "matched_contained"), tot("detector", "interactables")),
                     "matched_contained": tot("detector", "matched_contained"),
                     "recall_click": rate(tot("detector", "matched_click"), tot("detector", "interactables")),
                     "matched_click": tot("detector", "matched_click"),
                     "ms": mean_ms("detector", "detector")},
        "ocr": {"CER": rate(tot("ocr", "edits"), ocr_chars),
                "text_recall": rate(tot("ocr", "text_found"), tot("ocr", "text_labels")),
                "text_found": tot("ocr", "text_found"), "text_labels": tot("ocr", "text_labels"),
                "boxes": tot("ocr", "boxes"), "on_no_label": tot("ocr", "on_no_label"), "ms": mean_ms("ocr", "ocr")},
        "merge": {"CER": rate(tot("merge", "edits"), e2e_chars),
                  "text_recall": rate(tot("merge", "text_found"), tot("merge", "text_labels")),
                  "CER_strict": rate(tot("merge", "edits_strict"), e2e_chars),  # the old center rule, for reference
                  "text_recall_strict": rate(tot("merge", "text_found_strict"), tot("merge", "text_labels")),
                  "text_found": tot("merge", "text_found"),
                  "text_labels": tot("merge", "text_labels"), "lost_in_merge": tot("merge", "lost_in_merge"),
                  "det_dropped": tot("merge", "det_dropped"), "ms": mean_ms("merge", "merge")},
        "caption": {"captioned": tot("caption", "captioned"), "on_label": c_on,
                    "on_label_rate": rate(c_on, tot("caption", "captioned")), "ms": mean_ms("caption", "caption")},
        "total_ms": mean_ms("merge", "total"),
    }


def build(parses: list[Path] | Path | None, split: str, out: Path, manifest: Path = paths.DATA / "manifest.json",
          limit: int | None = None, proposals: Path | None = None, labels: str = "gt") -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    data = collect(parses, split, out.parent.resolve(), manifest, limit, proposals, labels)
    out.write_text(render(data))
    return data


def render(data: dict) -> str:
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    return TEMPLATE.read_text().replace("/*__DATA__*/{}", payload)


_FINDERS = {"craft": "CRAFT", "paddle_db": "PaddleOCR-DB", "yolo": "YOLO", "gt": "labeled boxes"}
_OPTS = {"canvas_size": "{} px", "qnnpack": "int8 (qnnpack)", "batch_size": "batch {}", "min_score": "min conf {}",
         "model": "{}", "second_pass": "2nd pass {}", "threads": "{} threads"}
_READERS = {"easyocr": "EasyOCR", "easyocr_fast": "EasyOCR batched", "easyocr_onnx": "EasyOCR ONNX"}


def _spec(spec: str | None, names: dict) -> tuple[str, list[str]]:
    name, _, args = (spec or "").partition(":")
    opts = []
    for a in filter(None, args.split(",")):
        k, _, v = a.partition("=")
        if k == "qnnpack" and v != "True":
            continue
        opts.append(_OPTS.get(k, k + "={}").format(v))
    return names.get(name, name), opts


def nice_name(info: dict) -> str:
    """A readable name for a run, e.g. 'CRAFT 960 px → EasyOCR' or 'Baseline: CRAFT → EasyOCR'."""
    c = info.get("components") or {}
    if info.get("pipeline") != "ocr-bench":
        return "OmniParser v2 full pipeline" if info.get("pipeline") == "omniparser_v2" else (info.get("pipeline") or info["name"])
    fspec, rspec = info.get("finder_spec"), info.get("reader_spec")
    f, fo = _spec(fspec, _FINDERS)
    r, ro = _spec(rspec, _READERS)
    if rspec and rspec.startswith("easyocr_onnx") and not any("int8" in o or o == "fp32" for o in ro):
        ro = ["both_int8"] + ro  # the reader's default model
    side = lambda n, o: n + (" " + ", ".join(o) if o else "")
    name = f"{side(f, fo)} → {side(r, ro)}"
    if info.get("kind") == "speed":
        return "Speed · " + name + ("  · reader only (cached boxes)" if info.get("boxes") == "cache" else "")
    if fspec == "craft" and rspec == "easyocr" and info.get("boxes") == "run":
        name = "Baseline: " + name
    elif info.get("boxes") == "cache":
        name += "  · reader only (cached boxes)"
    return name


def run_info(parses_dir: Path) -> dict:
    """What produced a parses dir: the run summary <run>.json written next to <run>/ by fastparse.eval.run."""
    run = Path(parses_dir).resolve().parent
    info = {"name": run.name}
    if "-vs-baseline__" in run.name:  # ocr-bench names encode this; a run still in progress has no summary yet
        info["split"], info["labels"] = run.name.split("-vs-baseline__")[0], "baseline"
        info["partial"] = True
        first = next(iter(sorted(Path(parses_dir).glob("*.json"))), None)
        pipe = ParseResult.load(first).meta.get("pipeline", "") if first else ""
        if pipe.startswith("ocr:"):  # "ocr:<finder>[ (cached)]+<reader>"
            f, _, r = pipe[4:].partition("+")
            info.update(pipeline="ocr-bench", finder_spec=f.replace(" (cached)", ""), reader_spec=r,
                        boxes="cache" if "(cached)" in f else "run")
    summ = run.parent / f"{run.name}.json"  # not with_suffix: run names can contain dots (min_score=0.5)
    if summ.exists():
        d = json.loads(summ.read_text())
        info.pop("partial", None)
        info.update({k: d[k] for k in ("pipeline", "device", "split", "time", "components", "model_size_mb",
                                       "ocr_dynamic_int8", "labels") if d.get(k) is not None})
        if "finder" in d or "reader" in d:  # an ocr-bench run
            finder = d.get("finder") or "gt boxes"
            if d.get("boxes") == "cache":
                finder += " (cached)"
            info["pipeline"] = "ocr-bench"
            info["finder_spec"], info["reader_spec"], info["boxes"] = d.get("finder") or "gt", d.get("reader"), d.get("boxes")
            info["components"] = {"finder": finder, "reader": d.get("reader")}
            info["ocr_dynamic_int8"] = d.get("reader_dynamic_int8")
        info["commit"] = ((d.get("env") or {}).get("git_commit") or "")[:8]
    info["kind"] = run_kind(info)
    info["title"] = nice_name(info) + ("  (unfinished)" if info.get("partial") else "")
    if summ.exists():
        info["summary"] = str(summ)
        sp = (d.get("speed") or {}).get("overall") or {}
        keys = ["ocr.det", "ocr.rec", "ocr"] if info.get("pipeline") == "ocr-bench" else \
            [k for k in ("detector", "ocr", "caption", "merge", "total") if k in sp]
        info["speed"] = {k: {"median": round(sp[k]["median"], 1), "p90": round(sp[k]["p90"], 1)} for k in keys if k in sp}
        m = d.get("reader_metrics") or d.get("ocr") or {}
        if info.get("split") == "test" and info.get("labels") != "baseline":
            m = {}  # scored on test's true labels: kept out of sight during development
        info["metrics"] = {k: m[k] for k in ("CER", "text_recall") if k in m}
    return info


def run_kind(info: dict) -> str:
    """baseline | speed (same output, timing a change) | components (different models or settings)."""
    if info.get("pipeline") != "ocr-bench":  # full-pipeline runs
        return "baseline" if info.get("pipeline") in ("omniparser_v2", None) else "components"
    f, r = info.get("finder_spec") or "", info.get("reader_spec") or ""
    rname, _, ropts = r.partition(":")
    opts = dict(o.split("=", 1) for o in ropts.split(",") if "=" in o)
    if f == "craft" and rname == "easyocr":
        if not ropts and info.get("boxes") == "run":
            return "baseline"
        if info.get("boxes") == "cache" or set(opts) <= {"batch_size", "qnnpack"}:
            return "speed"
    # readers that keep the baseline's weights and text: batching (easyocr_fast) or the FP32 ONNX export
    if f == "craft" and (rname == "easyocr_fast" and opts.get("quantize") not in ("True", "1")
                         or rname == "easyocr_onnx" and opts.get("model") == "fp32"):
        return "speed"
    return "components"


def collect(parses: list[Path] | Path | None, split: str, out_dir: Path, manifest: Path = paths.DATA / "manifest.json",
            limit: int | None = None, proposals: Path | None = None, labels: str = "gt") -> dict:
    """The page's data; image paths are relative to out_dir."""
    dirs = [parses] if isinstance(parses, Path) else list(parses or [])
    found: dict[str, Path] = {}
    src: dict[str, int] = {}
    for i, d in enumerate(dirs):  # later directories fill ids the earlier ones don't have
        for p in sorted(Path(d).glob("*.json")):
            if p.stem not in found:
                found[p.stem], src[p.stem] = p, i
    samples = load_samples(split, manifest, labeled_only=labels == "gt")
    if dirs:
        samples = [s for s in samples if s.id in found]
    samples = samples[:limit]
    per_ms: dict[int, dict] = {}  # run index -> screenshot id -> stage ms, from the run summary
    for i, d in enumerate(dirs):
        summ = run_info(d).get("summary")
        if summ:
            rows = (json.loads(Path(summ).read_text()).get("speed") or {}).get("per_image") or []
            per_ms[i] = {r["id"]: r["ms"] for r in rows if "id" in r and "ms" in r}
    ref = None
    if labels == "baseline" and samples:  # the baseline's own OCR output stands in for hand labels
        from fastparse.eval.ocr_bench import baseline_labels
        ref = baseline_labels(samples, "cpu")
    if not samples:
        sys.exit(f"no labeled screenshots in split {split!r}" + (" with a parse" if dirs else ""))
    props = json.loads(Path(proposals).read_text()) if proposals else None
    screens = []
    for s in samples:
        label = ref[s.id] if ref else s.load_label()
        pred = ParseResult.load(found[s.id]) if dirs else None
        item = screen_payload(s, label, pred, out_dir)
        if dirs:
            item["run"] = src[s.id]
            if s.id in per_ms.get(src[s.id], {}):
                item["speed_ms"] = {k: round(v) for k, v in per_ms[src[s.id]][s.id].items()}
        if props is not None:
            changes = props["screens"].get(s.id, [])
            if changes and props.get("round") in label.meta:  # apply_label_fixes.py skips a label that has the key
                sys.exit(f"{s.id} already records a round named {props['round']!r}: give the proposals a new round name")
            item["fixes"] = fixes_payload(s, label, pred, changes)
        screens.append(item)
    title = f"labels · {split}" + (" · vs baseline" if ref else "")
    if dirs:
        first = ParseResult.load(found[samples[0].id])
        title = f"{first.meta.get('pipeline', '?')} · " + " + ".join(Path(d).parent.name for d in dirs)
    runs = [run_info(d) for d in dirs]
    for r in runs:
        if not r.get("pipeline"):
            r["pipeline"] = first.meta.get("pipeline")
    ocr_only = bool(runs) and all(r.get("pipeline") == "ocr-bench" for r in runs)
    data = {"title": title, "runs": runs, "labels": labels, "ocr_only": ocr_only, "has_pred": bool(dirs), "screens": screens, "summary": _summary(screens),
            "fix_categories": props["categories"] if props else None,
            "fix_round": props.get("round", "review2") if props else None,  # names the downloaded fixes file
            "colors": {k: "rgb(%d,%d,%d)" % c for k, c in COLORS.items()}}
    return data


def discover_runs(root: Path = paths.RESULTS) -> list[dict]:
    """Every run under results/ that saved parses, newest first."""
    found = []
    for d in root.rglob("parses"):
        if d.is_dir() and any(d.glob("*.json")):
            info = run_info(d)
            found.append({"path": str(d.relative_to(ROOT)), "name": info["name"], "split": info.get("split"),
                          "labels": info.get("labels") or "gt", "title": info["title"], "kind": info["kind"],
                          "speed": info.get("speed"), "metrics": info.get("metrics"),
                          "size_mb": (info.get("model_size_mb") or {}).get("total"),
                          "n": sum(1 for _ in d.glob("*.json")), "time": info.get("time") or ""})
    order = {"baseline": 0, "components": 1, "speed": 2}
    return sorted(found, key=lambda r: (order[r["kind"]], r["split"] != "test", r["title"]))


def resolve_labels(labels: str, split: str, runs: list[dict]) -> str:
    if labels != "auto":
        return labels
    return "baseline" if any(r.get("labels") == "baseline" for r in runs) else "gt"


def serve(args: argparse.Namespace, port: int) -> None:
    """Serve the page live: every load re-reads labels, parses, proposals and the template."""
    import functools
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    class Handler(SimpleHTTPRequestHandler):
        def do_GET(self):
            from urllib.parse import parse_qs, urlparse
            url = urlparse(self.path)
            if url.path not in ("/", "/index.html"):
                return super().do_GET()  # images etc., from the repo root
            try:
                if args.parses:  # fixed runs from the command line
                    parses, split = args.parses, args.split
                    labels = resolve_labels(args.labels, split, [run_info(d) for d in parses])
                    choices, current = None, None
                else:  # browse everything under results/
                    choices = discover_runs()
                    want = parse_qs(url.query).get("run", [None])[0]
                    pick = next((r for r in choices if r["path"] == want), None if want == "" else
                                next((r for r in choices if r["kind"] == "components"), choices[0] if choices else None))
                    current = pick["path"] if pick else ""
                    parses = [ROOT / pick["path"]] if pick else None
                    split = (pick or {}).get("split") or args.split
                    labels = args.labels if args.labels != "auto" else (pick["labels"] if pick else "gt")
                    if args.labels == "auto" and split == "test" and parses:
                        labels = "baseline"  # test's true labels stay unseen during development
                data = collect(parses, split, ROOT, args.manifest, args.limit, args.proposals, labels)
                data["run_choices"], data["run_current"] = choices, current
                body = render(data).encode()
                code = 200
            except (Exception, SystemExit) as e:
                body, code = f"<pre>viewer build failed: {e!r}</pre>".encode(), 500
            self.send_response(code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(ROOT)))
    print(f"live viewer at http://127.0.0.1:{port}/  (refresh to pick up changes; Ctrl-C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parses", type=Path, action="append", default=None,
                    help="results/<run>/parses from fastparse-eval --save-parses (repeat to combine runs)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--manifest", type=Path, default=paths.DATA / "manifest.json")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--proposals", type=Path, default=None, help="proposed label changes to review (adds a Labels tab)")
    ap.add_argument("--out", type=Path, default=None, help="default: next to the first parses dir, or results/label_viewer.html")
    ap.add_argument("--serve", type=int, nargs="?", const=8765, default=None, metavar="PORT",
                    help="serve live instead of writing a file: each refresh rebuilds from current files (default port 8765)")
    ap.add_argument("--labels", choices=["auto", "gt", "baseline"], default="auto",
                    help="compare against hand labels or the baseline's OCR output; auto = what the run was scored on")
    args = ap.parse_args()
    if args.serve is not None:
        return serve(args, args.serve)
    args.labels = resolve_labels(args.labels, args.split, [run_info(d) for d in args.parses or []])
    if args.labels == "gt" and args.split == "test" and args.parses:
        print("note: comparing test parses against the true labels; pass --labels baseline to keep them clean")
    out = args.out or (args.parses[0].parent / "viewer.html" if args.parses else paths.RESULTS / "label_viewer.html")
    data = build(args.parses, args.split, out, args.manifest, args.limit, args.proposals, args.labels)
    print(f"{len(data['screens'])} screenshots -> {out.resolve()}")


if __name__ == "__main__":
    main()
