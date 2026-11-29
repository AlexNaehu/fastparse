"""Draft-label tools: DOM labels for web pages (tools/dom_labels.js) and review-box snapping."""
from pathlib import Path

import numpy as np
import pytest

from tools.apply_label_fixes import snap

PAGE = """<html><body style="margin:0;font:16px Arial">
  <button id="send" style="position:absolute;left:20px;top:20px;width:80px;height:30px">Send</button>
  <button aria-label="Close" style="position:absolute;left:120px;top:20px;width:32px;height:32px;padding:0">
    <svg width="16" height="16"><path d="M0 0L16 16" stroke="black"/></svg></button>
  <p style="position:absolute;left:20px;top:80px;margin:0;font-family:Arial,'Segoe UI Symbol'">Hello <b>world</b></p>
  <a href="#" style="position:absolute;left:20px;top:120px">Docs</a>
  <input placeholder="Search" style="position:absolute;left:20px;top:160px;width:200px">
  <button style="position:absolute;left:300px;top:20px;display:none">Hidden</button>
  <button style="position:absolute;left:300px;top:80px">Covered</button>
  <div style="position:absolute;left:290px;top:70px;width:200px;height:60px;background:#fff"></div>
  <label style="position:absolute;left:20px;top:200px;width:20px;height:20px">
    <input type="checkbox" style="position:absolute;inset:0;margin:0;opacity:0">
    <span style="display:block;width:18px;height:18px;border:1px solid #333"></span></label>
  <button style="position:absolute;left:60px;top:200px;width:30px;height:30px;padding:0">
    <span style="font-family:'Material Icons';font-size:12px">menu</span></button>
  <a href="#" style="position:absolute;left:120px;top:200px"><span style="display:inline-block;width:60px;height:40px;
    background:#c00"></span></a>
  <p style="position:absolute;left:20px;top:260px;margin:0">Read <a href="#">this</a>, now</p>
  <p style="position:absolute;left:300px;top:200px;margin:0;color:transparent">Ghost</p>
  <button style="position:absolute;left:200px;top:300px">Save<span style="position:absolute;width:1px;height:1px;
    overflow:hidden;clip:rect(0 0 0 0)"> as a draft</span></button>
  <a href="#" style="position:absolute;left:440px;top:20px;display:flex;gap:8px"><span style="display:block">Inbox</span>
    <span style="display:inline-block;padding:0 4px;background:#ddd">12</span></a>
  <h2 style="position:absolute;left:20px;top:300px;margin:0;display:flex;gap:6px;font-size:20px">
    <span>One</span> <span>Workspace</span></h2>
  <table style="position:absolute;left:20px;top:350px;border-spacing:0"><tr>
    <td style="padding:0 3px">Safari on</td><td style="padding:0 3px">Samsung</td></tr></table>
  <a href="#" style="position:absolute;left:400px;top:260px;display:block;line-height:0"><img width="120" height="60"
    src="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='120' height='60'%3E%3Crect width='120'
    height='60' fill='red'/%3E%3C/svg%3E"></a>
</body></html>"""


@pytest.fixture(scope="module")
def labels():
    sync_api = pytest.importorskip("playwright.sync_api")
    js = (Path(__file__).resolve().parents[1] / "tools" / "dom_labels.js").read_text()
    with sync_api.sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": 640, "height": 400})
        page.set_content(PAGE)
        out = page.evaluate(js)
        browser.close()
    return out


def find(labels, **kw):
    return [e for e in labels if all(e.get(k) == v for k, v in kw.items())]


def test_controls_are_labeled(labels):
    assert find(labels, type="button", text="Send", interactable=True)
    assert find(labels, type="link", text="Docs", interactable=True)
    assert find(labels, type="input", text="Search", interactable=True)


def test_icon_only_button_is_one_icon_with_its_name(labels):
    (close,) = find(labels, type="icon", caption="Close")
    assert close["interactable"] and close["bbox"][0] == pytest.approx(120 / 640, abs=1e-3)


def test_text_lines_join_inline_runs(labels):
    # A font stack ending in a symbol font is still text, and "Hello <b>world</b>" is one OCR line.
    assert find(labels, type="text", text="Hello world")


def test_hidden_and_covered_elements_are_skipped(labels):
    assert not find(labels, text="Hidden") and not find(labels, text="Covered")


def test_boxes_are_normalized_to_the_viewport(labels):
    (send,) = find(labels, type="button", text="Send")
    assert send["bbox"] == pytest.approx([20 / 640, 20 / 400, 100 / 640, 50 / 400], abs=1e-3)


def test_custom_checkbox_with_transparent_input_is_a_checkbox(labels):
    (box,) = find(labels, type="checkbox")
    assert box["bbox"] == pytest.approx([20 / 640, 200 / 400, 40 / 640, 220 / 400], abs=1e-3)


def test_icon_font_ligature_is_not_text(labels):
    assert not find(labels, text="menu") and find(labels, type="icon", source="dom:button")


def test_inline_link_takes_its_childs_size(labels):
    (logo,) = [e for e in find(labels, type="link") if e["bbox"][0] == pytest.approx(120 / 640, abs=1e-3)]
    assert logo["bbox"][3] - logo["bbox"][1] == pytest.approx(40 / 400, abs=2e-3)


def test_touching_runs_join_without_a_space_and_transparent_text_is_skipped(labels):
    assert find(labels, type="text", text="Read this, now") and not find(labels, text="Ghost")


def test_image_filling_its_link_is_not_a_second_box(labels):
    at = [e for e in labels if e["bbox"][0] == pytest.approx(400 / 640, abs=1e-3)]
    assert [e["type"] for e in at] == ["link"]


def test_control_text_is_what_is_shown_not_its_screen_reader_text(labels):
    assert find(labels, type="button", text="Save") and not find(labels, text="Save as a draft")


def test_control_text_spans_its_badge(labels):
    assert find(labels, type="link", text="Inbox 12")


def test_spaces_follow_the_source_and_table_cells_stay_apart(labels):
    assert find(labels, type="text", text="One Workspace")
    assert find(labels, type="text", text="Safari on") and find(labels, type="text", text="Samsung")


def test_snap_tightens_a_loose_box_to_the_element():
    img = np.full((100, 100, 3), 255, np.uint8)
    img[30:50, 40:70] = 0
    assert snap(img, [25, 20, 80, 60]) == [40, 30, 70, 50]


def test_snap_keeps_the_box_when_nothing_stands_out():
    img = np.full((50, 50, 3), 200, np.uint8)
    assert snap(img, [5, 5, 20, 20]) == [5, 5, 20, 20]
