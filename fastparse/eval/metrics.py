"""Accuracy metrics shared by the whole team.

Detector: COCO mAP@0.5 and mAP@0.5:0.95 (pycocotools, up to 1000 boxes per
screen), plus recall/precision at IoU 0.5 at the deployed score threshold,
overall and for small elements. "Small" means under 32x32 *logical* pixels
(pixel area / scale^2), so Retina and 1x screenshots are judged alike.
IoU undercounts a detector that boxes a whole control (a pill tab, a toolbar
button) whose label boxes only its text or glyph, so two more recalls sit
beside it: ``recall_contained`` (contained_match: a box holding exactly one
labeled element counts as it) and ``recall_click`` (click_match: the box's
center lands on the element, which is what an agent clicking it does).

OCR: character error rate (CER) per ground-truth text element. Predicted text
whose box center falls inside the element is joined in reading order; text
that was never found counts as all deletions, so missing text is penalized,
not ignored. That strict rule assumes one predicted text element per labeled
line. ``CER_contained`` / ``text_recall_contained`` also credit text that a
pipeline moved onto a larger box (OmniParser's merge puts a list row's lines,
or a sidebar item's word, on the detector's whole-control box): see
``match_text_contained``.

Icons: label accuracy on ground-truth icons that carry a ``caption``, after an
optional caption->label map (Alex's label list).
"""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np

from fastparse.components.base import Detections
from fastparse.schema import Element, ParseResult

SMALL_AREA = 32 * 32  # logical px^2, COCO's "small"


# --------------------------------------------------------------------------- geometry

def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-12)


def greedy_match(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray | None, thr: float = 0.5) -> np.ndarray:
    """For each GT box, the index of its matched prediction (or -1). Highest-score predictions match first."""
    match = -np.ones(len(gt), dtype=int)
    if len(gt) == 0 or len(pred) == 0:
        return match
    ious = iou_matrix(pred, gt)
    order = np.argsort(-scores) if scores is not None else np.arange(len(pred))
    for p in order:
        cand = np.where((ious[p] >= thr) & (match < 0))[0]
        if len(cand):
            match[cand[np.argmax(ious[p, cand])]] = p
    return match


def _inter_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Intersection area between (N,4) and (M,4) xyxy boxes."""
    return (np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None) *
            np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None))


def contained_match(gt: np.ndarray, pred: np.ndarray, scores: np.ndarray | None, thr: float = 0.5,
                    contain: float = 0.8) -> np.ndarray:
    """greedy_match, then also: a GT box left unmatched is matched to an unused prediction that holds
    >= `contain` of its area and holds no other GT box that way.

    Labels often box a control's text or glyph while a detector boxes the whole control (a pill tab, a
    toolbar button, a menu row), so IoU stays under `thr` though the box is clearly that element. A box
    holding several GT elements (one box for a group) still matches none of them by this rule.
    """
    match = greedy_match(gt, pred, scores, thr)
    if len(gt) == 0 or len(pred) == 0:
        return match
    g_area = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    holds = (_inter_matrix(gt, pred) >= contain * g_area[:, None]) & (g_area[:, None] > 0)  # (G, P)
    used = set(match[match >= 0].tolist())
    p_area = (pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1])
    for gi in np.flatnonzero(match < 0):
        cand = [int(j) for j in np.flatnonzero(holds[gi]) if j not in used and holds[:, j].sum() == 1]
        if cand:
            j = min(cand, key=lambda j: p_area[j])  # the tightest box around it
            match[gi] = j
            used.add(j)
    return match


def click_match(gt: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """For each GT box, the prediction whose center falls inside it (or -1): where an agent clicking that
    box would land. Each prediction clicks one GT box, the smallest its center falls in, so one box over a
    group hits one element of it."""
    match = -np.ones(len(gt), dtype=int)
    if len(gt) == 0 or len(pred) == 0:
        return match
    centers = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], 1)
    inside = _centers_inside(centers, gt)  # (P, G)
    g_area = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    for p in np.argsort((pred[:, 2] - pred[:, 0]) * (pred[:, 3] - pred[:, 1]), kind="stable"):  # tightest first
        cand = [int(g) for g in np.flatnonzero(inside[p]) if match[g] < 0]
        if cand:
            match[min(cand, key=lambda g: g_area[g])] = p
    return match


def _px(boxes: np.ndarray, w: int, h: int) -> np.ndarray:
    return boxes * np.array([w, h, w, h], dtype=np.float64)


# --------------------------------------------------------------------------- detector

def detector_targets(label: ParseResult, which: str = "interactable") -> np.ndarray:
    els = [e for e in label.elements if which == "all" or e.interactable]
    return np.array([e.bbox for e in els], dtype=np.float64).reshape(-1, 4)


def detector_metrics(items: list[tuple[ParseResult, Detections, Detections, float]]) -> dict:
    """items: (label, detections at low conf for mAP, detections at deployed conf, scale) per image."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    images, anns, dets = [], [], []
    tp = n_gt = n_pred = tp_small = n_small = 0
    tp_c = tp_c_small = tp_k = tp_k_small = 0
    for img_id, (label, low, deployed, scale) in enumerate(items):
        w, h = label.width, label.height
        images.append({"id": img_id, "width": w, "height": h})
        gt = _px(detector_targets(label), w, h)
        for b in gt:
            bw, bh = b[2] - b[0], b[3] - b[1]
            anns.append({"id": len(anns) + 1, "image_id": img_id, "category_id": 1, "iscrowd": 0,
                         "bbox": [b[0], b[1], bw, bh], "area": bw * bh / scale ** 2})
        for b, s in zip(_px(low.boxes, w, h), low.scores):
            dets.append({"image_id": img_id, "category_id": 1, "score": float(s),
                         "bbox": [b[0], b[1], b[2] - b[0], b[3] - b[1]]})
        # Recall / precision at the deployed threshold.
        pred = _px(deployed.boxes, w, h)
        m = greedy_match(gt, pred, deployed.scores)
        small = ((gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) / scale ** 2) < SMALL_AREA
        tp += int((m >= 0).sum()); n_gt += len(gt); n_pred += len(pred)
        tp_small += int((m[small] >= 0).sum()); n_small += int(small.sum())
        mc, mk = contained_match(gt, pred, deployed.scores), click_match(gt, pred)
        tp_c += int((mc >= 0).sum()); tp_c_small += int((mc[small] >= 0).sum())
        tp_k += int((mk >= 0).sum()); tp_k_small += int((mk[small] >= 0).sum())

    out = {"images": len(items), "gt_boxes": n_gt, "gt_small": n_small,
           "recall@0.5": tp / max(n_gt, 1), "precision@0.5": tp / max(n_pred, 1),
           "recall_small@0.5": tp_small / max(n_small, 1),
           "recall_contained": tp_c / max(n_gt, 1), "precision_contained": tp_c / max(n_pred, 1),
           "recall_small_contained": tp_c_small / max(n_small, 1),
           "recall_click": tp_k / max(n_gt, 1), "precision_click": tp_k / max(n_pred, 1),
           "recall_small_click": tp_k_small / max(n_small, 1)}
    if anns and dets:
        coco_gt = COCO()
        coco_gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "element"}]}
        with contextlib.redirect_stdout(io.StringIO()):
            coco_gt.createIndex()
            coco_dt = coco_gt.loadRes(dets)
            ev = COCOeval(coco_gt, coco_dt, "bbox")
            ev.params.maxDets = [10, 100, 1000]  # busy screens have hundreds of elements
            ev.evaluate(); ev.accumulate(); ev.summarize()
        s = ev.stats
        # pycocotools' stats[0] always uses maxDets=100 whatever params.maxDets says, which understates
        # mAP@0.5:0.95 on screens with > 100 elements. Read it at maxDets=1000 from the precision table instead
        # (IoU x recall x class x area x maxDets; area index 0 = "all", maxDets index 2 = 1000).
        p = ev.eval["precision"][:, :, :, 0, 2]
        out.update({"mAP@0.5:0.95": float(p[p > -1].mean()), "mAP@0.5": float(s[1]), "AP_small": float(s[3]),
                    "AR_small@1000": float(s[9])})
    return out


# --------------------------------------------------------------------------- OCR

def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _reading_order(els: list[Element]) -> list[Element]:
    return sorted(els, key=lambda e: (round((e.bbox[1] + e.bbox[3]) / 2, 2), e.bbox[0]))


def match_text_elements(label: ParseResult, pred: ParseResult) -> list[tuple[Element, list[Element], str]]:
    """For each GT text element: (element, predicted text elements whose box center lies inside it,
    their text joined in reading order). The rule ocr_metrics scores, shared with tools/view_parses.py."""
    pred_text = [e for e in pred.elements if e.text]
    centers = np.array([[(e.bbox[0] + e.bbox[2]) / 2, (e.bbox[1] + e.bbox[3]) / 2] for e in pred_text]).reshape(-1, 2)
    out = []
    for g in label.elements:
        if not g.text or not _norm(g.text):
            continue
        inside = [pred_text[i] for i in np.where(
            (centers[:, 0] >= g.bbox[0]) & (centers[:, 0] <= g.bbox[2]) &
            (centers[:, 1] >= g.bbox[1]) & (centers[:, 1] <= g.bbox[3]))[0]]
        out.append((g, inside, _norm(" ".join(e.text for e in _reading_order(inside)))))
    return out


def _edit_row(ref: np.ndarray, hyp: np.ndarray, free_start: bool) -> np.ndarray:
    """Last row of the edit-distance table of ref (rows) against hyp (columns): entry j is the cost of
    aligning all of ref with hyp[:j], or with any hyp[k:j] when free_start (skipped leading text is free)."""
    n = len(hyp)
    ar = np.arange(n + 1)
    row = np.zeros(n + 1, dtype=np.int64) if free_start else ar.copy()
    for c in ref:
        tmp = np.empty(n + 1, dtype=np.int64)
        tmp[0] = row[0] + 1
        tmp[1:] = np.minimum(row[:-1] + (hyp != c), row[1:] + 1)  # substitute/match, or delete c
        row = np.minimum.accumulate(tmp - ar) + ar  # then any run of insertions from the left
    return row


def best_substring(ref: str, hyp: str) -> tuple[int, int, int]:
    """(edits, start, end): the substring hyp[start:end] closest to ref in edit distance (the shortest on ties).

    Text before and after the substring costs nothing, so ref found inside a longer reading scores its
    own misreads only. edits <= len(ref): matching the empty substring deletes all of ref.
    """
    if not ref or not hyp:
        return len(ref), 0, 0
    r, h = (np.frombuffer(s.encode("utf-32-le"), dtype=np.uint32) for s in (ref, hyp))
    fwd = _edit_row(r, h, free_start=True)
    end = int(np.argmin(fwd))
    back = _edit_row(r[::-1], h[:end][::-1], free_start=False)  # anchored at end, start free
    return int(fwd[end]), end - int(np.argmin(back)), end


def match_text_contained(label: ParseResult, pred: ParseResult, contain: float = 0.8,
                         found_cer: float = 0.5) -> tuple[list[tuple[Element, bool, str]], int, int]:
    """For each GT text element: (element, found, the predicted text credited to it). Also returns the
    predicted text characters (non-space) credited to no element, and all predicted text characters.

    Unlike match_text_elements, a predicted box may be larger than the labeled line. A predicted box
    relates to the GT lines it contains (>= `contain` of a line's area inside it) and to the line its
    center falls in.
    - A box related to exactly one line, with its center in that line, is a reading of that line; several
      such readings are joined in reading order (the strict rule's case: tight OCR boxes, words split in two).
    - Any other related box holds the text of the lines it relates to in one string, maybe with unlabeled
      text too: a list row's heading, date and paragraph, or a sidebar row's word on a box whose center
      misses it. Each of those lines is credited with the closest substring of that string; lines are
      credited best match first, and a credited stretch can't be credited again, so one reading never
      counts for two lines. A line is found this way only when its substring has CER <= `found_cer`;
      otherwise it is missed, as all deletions, and the string is left for other lines.
    A line with no related box is missed. Text in no credited stretch is unused: it costs nothing here,
    so report it beside the CER to catch invented text.
    """
    gts = [g for g in label.elements if g.text and _norm(g.text)]
    preds = [p for p in pred.elements if p.text and _norm(p.text)]
    refs = [_norm(g.text) for g in gts]
    texts = [_norm(p.text) for p in preds]
    G = np.array([g.bbox for g in gts], dtype=np.float64).reshape(-1, 4)
    P = np.array([p.bbox for p in preds], dtype=np.float64).reshape(-1, 4)
    centers = np.stack([(P[:, 0] + P[:, 2]) / 2, (P[:, 1] + P[:, 3]) / 2], 1)
    inter = (np.clip(np.minimum(P[:, None, 2], G[None, :, 2]) - np.maximum(P[:, None, 0], G[None, :, 0]), 0, None) *
             np.clip(np.minimum(P[:, None, 3], G[None, :, 3]) - np.maximum(P[:, None, 1], G[None, :, 1]), 0, None))
    g_area = (G[:, 2] - G[:, 0]) * (G[:, 3] - G[:, 1])
    center_in = _centers_inside(centers, G)
    rel = center_in | ((inter >= contain * g_area[None, :]) & (g_area[None, :] > 0))

    credited: dict[int, str] = {}
    unused = 0
    readings: dict[int, list[int]] = {}
    holders = []
    for pi, row in enumerate(rel):
        gs = np.flatnonzero(row)
        if len(gs) == 1 and center_in[pi, gs[0]]:
            readings.setdefault(int(gs[0]), []).append(pi)
        elif len(gs):  # holds several lines, or one line its center misses (it may also hold unlabeled text)
            holders.append(pi)
        else:
            unused += len(texts[pi].replace(" ", ""))
    for gi, ps in readings.items():
        credited[gi] = _norm(" ".join(e.text for e in _reading_order([preds[i] for i in ps])))

    free = {pi: [(0, len(texts[pi]))] for pi in holders}  # stretches of each holder's text not yet credited

    def best(gi: int, pi: int) -> tuple[int, int, int]:
        out = (len(refs[gi]), 0, 0)
        for a, z in free[pi]:
            d, s, e = best_substring(refs[gi], texts[pi][a:z])
            if d < out[0]:
                out = (d, a + s, a + e)
        return out

    cand = {(int(gi), pi): best(int(gi), pi) for pi in holders for gi in np.flatnonzero(rel[pi]) if gi not in credited}
    while cand:
        (gi, pi), (d, s, e) = min(cand.items(), key=lambda kv: (kv[1][0] / len(refs[kv[0][0]]), -len(refs[kv[0][0]])))
        if d > found_cer * len(refs[gi]):
            break  # the best remaining match is too poor, so all the rest are too
        credited[gi] = texts[pi][s:e]
        free[pi] = [seg for a, z in free[pi] for seg in (((a, s), (e, z)) if a <= s and e <= z else ((a, z),))
                    if seg[1] > seg[0]]
        cand = {k: v for k, v in cand.items() if k[0] != gi}
        for k, (_, s2, e2) in list(cand.items()):
            if k[1] == pi and s2 < e and s < e2:  # its best stretch was just taken
                cand[k] = best(*k)
    for pi in holders:
        unused += sum(len(texts[pi][a:z].replace(" ", "")) for a, z in free[pi])

    pred_chars = sum(len(t.replace(" ", "")) for t in texts)
    return [(g, i in credited, credited.get(i, "")) for i, g in enumerate(gts)], unused, pred_chars


def ocr_metrics(pairs: list[tuple[ParseResult, ParseResult]]) -> dict:
    """pairs: (label, prediction). Micro-averaged CER over all GT text characters.

    CER / text_recall: the strict rule (match_text_elements). CER_contained / text_recall_contained: the rule
    that also credits text moved onto a larger box (match_text_contained), with pred_chars_unused, the
    predicted text characters credited to no labeled line, out of pred_chars.
    """
    from rapidfuzz.distance import Levenshtein

    edits = chars = found = total = 0
    edits_ci = 0
    c_edits = c_found = unused = pred_chars = 0
    for label, pred in pairs:
        for g, inside, hyp in match_text_elements(label, pred):
            ref = _norm(g.text)
            edits += Levenshtein.distance(ref, hyp)
            edits_ci += Levenshtein.distance(ref.lower(), hyp.lower())
            chars += len(ref)
            found += bool(inside)
            total += 1
        matches, u, n = match_text_contained(label, pred)
        for g, ok, hyp in matches:
            c_edits += Levenshtein.distance(_norm(g.text), hyp)
            c_found += ok
        unused += u
        pred_chars += n
    return {"text_elements": total, "chars": chars, "CER": edits / max(chars, 1),
            "CER_case_insensitive": edits_ci / max(chars, 1), "text_recall": found / max(total, 1),
            "CER_contained": c_edits / max(chars, 1), "text_recall_contained": c_found / max(total, 1),
            "pred_chars": pred_chars, "pred_chars_unused": unused}


def cer_aligned(pairs: list[tuple[str, str | None]]) -> dict:
    """CER over (reference, reading) pairs that are already matched one to one.

    For a reader given the labels' own text boxes: each box is scored only against its own reading.
    ocr_metrics' center rule would merge readings of overlapping or duplicated label boxes.
    A box the reader returned nothing for (None) counts as all deletions.
    """
    from rapidfuzz.distance import Levenshtein

    edits = edits_ci = chars = 0
    for ref, hyp in pairs:
        ref, hyp = _norm(ref), _norm(hyp or "")
        edits += Levenshtein.distance(ref, hyp)
        edits_ci += Levenshtein.distance(ref.lower(), hyp.lower())
        chars += len(ref)
    return {"text_elements": len(pairs), "chars": chars, "CER": edits / max(chars, 1),
            "CER_case_insensitive": edits_ci / max(chars, 1),
            "read_rate": sum(h is not None for _, h in pairs) / max(len(pairs), 1)}


def _centers_inside(centers: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """(N, M) bool: center n lies inside box m."""
    if len(centers) == 0 or len(boxes) == 0:
        return np.zeros((len(centers), len(boxes)), dtype=bool)
    c = centers[:, None, :]
    return ((c[..., 0] >= boxes[None, :, 0]) & (c[..., 0] <= boxes[None, :, 2]) &
            (c[..., 1] >= boxes[None, :, 1]) & (c[..., 1] <= boxes[None, :, 3]))


def finder_metrics(items: list[tuple[ParseResult, np.ndarray, np.ndarray | None]]) -> dict:
    """Text finder only, before any reading. items: (label, found boxes, reference boxes or None).

    Boxes are normalized xyxy. Against the labels, a GT text element counts as found when a box center
    lies inside it (the rule ocr_metrics uses), and a found box counts as on-text when its center lies in
    some GT text element. Labels can miss minor text, so on-text precision is a lower bound.
    Against a reference finder (the baseline's CRAFT boxes), recall/precision at IoU 0.5 measure how
    faithfully a compressed finder reproduces the original.
    """
    found = n_gt = on_text = n_pred = 0
    ref_tp = ref_n = ref_pred = 0
    for label, pred, ref in items:
        gt = np.array([e.bbox for e in label.elements if e.text and _norm(e.text)], dtype=np.float64).reshape(-1, 4)
        pred = np.asarray(pred, dtype=np.float64).reshape(-1, 4)
        centers = np.stack([(pred[:, 0] + pred[:, 2]) / 2, (pred[:, 1] + pred[:, 3]) / 2], 1)
        inside = _centers_inside(centers, gt)
        found += int(inside.any(0).sum()); n_gt += len(gt)
        on_text += int(inside.any(1).sum()); n_pred += len(pred)
        if ref is not None:
            ref = np.asarray(ref, dtype=np.float64).reshape(-1, 4)
            m = greedy_match(ref, pred, None)
            ref_tp += int((m >= 0).sum()); ref_n += len(ref); ref_pred += len(pred)
    out = {"images": len(items), "gt_text_elements": n_gt, "boxes": n_pred,
           "text_recall": found / max(n_gt, 1), "on_text_precision": on_text / max(n_pred, 1)}
    if ref_n or ref_pred:
        out.update({"ref_recall@0.5": ref_tp / max(ref_n, 1), "ref_precision@0.5": ref_tp / max(ref_pred, 1)})
    return out


# --------------------------------------------------------------------------- icons

def _norm_label(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", s.lower()).strip()


def icon_metrics(pairs: list[tuple[ParseResult, ParseResult]], label_map: dict[str, str] | None = None) -> dict:
    """pairs: (label, prediction). GT icons need a ``caption``; predictions are matched at IoU 0.5."""
    label_map = {_norm_label(k): _norm_label(v) for k, v in (label_map or {}).items()}
    correct = matched = total = 0
    for label, pred in pairs:
        gt = [e for e in label.elements if e.caption]
        pr = [e for e in pred.elements if e.caption]
        if not gt:
            continue
        m = greedy_match(np.array([e.bbox for e in gt]), np.array([e.bbox for e in pr]).reshape(-1, 4), None)
        for g, j in zip(gt, m):
            total += 1
            if j < 0:
                continue
            matched += 1
            p = _norm_label(pr[j].caption)
            correct += label_map.get(p, p) == _norm_label(g.caption)
    return {"labeled_icons": total, "matched": matched / max(total, 1), "label_accuracy": correct / max(total, 1)}


# --------------------------------------------------------------------------- size

def model_size_mb(files: dict[str, list[Path]]) -> dict[str, float]:
    def size(p: Path) -> int:
        p = Path(p)
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) if p.is_dir() else p.stat().st_size

    out = {k: round(sum(size(p) for p in v) / 1e6, 1) for k, v in files.items()}
    out["total"] = round(sum(out.values()), 1)
    return out
