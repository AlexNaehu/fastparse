// Draft labels for the visible viewport of a web page, in FastParse Element format (see capture_web.py).
// Evaluated by Playwright as `page.evaluate(src)`, so the file is a single arrow function.
() => {
  const W = innerWidth, H = innerHeight, MIN = 3, ICON = 48, ICON_BUTTON = 64;
  const SKIP = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "TEMPLATE", "HEAD", "IFRAME", "OPTION", "DATALIST"]);
  const ICON_FONT = /icons?\b|symbols?\b|awesome|glyph|codicon|feather|remixicon|bootstrap-icons/i;
  const isPUA = s => /^[\uE000-\uF8FF\s]+$/.test(s);  // private-use glyphs: icon fonts

  // Composed tree: walk light DOM and shadow roots alike.
  const els = [], texts = [], spaceBefore = new Map();
  let endsInSpace = true;
  const walk = root => {
    for (const n of root.childNodes) {
      if (n.nodeType === 1 && !SKIP.has(n.tagName)) {
        els.push(n);
        if (n.shadowRoot) walk(n.shadowRoot);
        walk(n);
      } else if (n.nodeType === 3) {
        if (n.data.trim()) { texts.push(n); spaceBefore.set(n, endsInSpace || /^\s/.test(n.data)); }
        endsInSpace = n.data.trim() ? /\s$/.test(n.data) : endsInSpace || n.data.length > 0;
      }
    }
  };
  walk(document.body);
  const up = n => (n.parentNode instanceof ShadowRoot ? n.parentNode.host : n.parentNode);
  const within = (a, b) => { for (let n = a; n; n = up(n)) if (n === b) return true; return false; };
  const style = new Map();
  const cs = el => { if (!style.has(el)) style.set(el, getComputedStyle(el)); return style.get(el); };

  // Visible rect: the box clipped by the viewport and by every ancestor that clips overflow.
  const clipRect = (r, node) => {
    let [x1, y1, x2, y2] = [Math.max(r.left, 0), Math.max(r.top, 0), Math.min(r.right, W), Math.min(r.bottom, H)];
    for (let a = up(node); a && a.nodeType === 1; a = up(a)) {
      const s = cs(a);
      if (s.overflowX !== "visible" || s.overflowY !== "visible") {
        const c = a.getBoundingClientRect();
        x1 = Math.max(x1, c.left); y1 = Math.max(y1, c.top); x2 = Math.min(x2, c.right); y2 = Math.min(y2, c.bottom);
      }
      if (s.position === "fixed") break;
    }
    return x2 - x1 >= MIN && y2 - y1 >= MIN ? [x1, y1, x2, y2] : null;
  };
  const deepHit = (x, y) => {
    let t = document.elementFromPoint(x, y);
    while (t && t.shadowRoot) { const u = t.shadowRoot.elementFromPoint(x, y); if (!u || u === t) break; t = u; }
    return t;
  };
  // Not covered: some sample point hits the element or its content. An element that ignores the pointer
  // is hit through, so for it a hit on an ancestor counts too.
  const onTop = (el, b) => {
    const passThrough = cs(el).pointerEvents === "none";
    for (const [fx, fy] of [[0.5, 0.5], [0.25, 0.3], [0.75, 0.3], [0.25, 0.7], [0.75, 0.7]]) {
      const t = deepHit(b[0] + fx * (b[2] - b[0]), b[1] + fy * (b[3] - b[1]));
      if (t && (within(t, el) || (passThrough && within(el, t)))) return true;
    }
    return false;
  };
  const shown = el => el.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true });
  // A custom checkbox keeps its native input on top of the drawn box, at opacity 0: that input still counts.
  const toggle = el => el.tagName === "INPUT" && /^(checkbox|radio)$/i.test(el.type);
  const rectOf = el => {  // an inline element (a logo link) is only its line box; its children give its real size
    const q = el.getBoundingClientRect(), r = { left: q.left, top: q.top, right: q.right, bottom: q.bottom };
    if (cs(el).display === "inline") for (const c of el.children) {
      const k = c.getBoundingClientRect();
      if (k.width && k.height) Object.assign(r, { left: Math.min(r.left, k.left), top: Math.min(r.top, k.top),
                                                  right: Math.max(r.right, k.right), bottom: Math.max(r.bottom, k.bottom) });
    }
    return r;
  };
  const box = el => {
    if (!(toggle(el) ? el.checkVisibility({ checkVisibilityCSS: true }) : shown(el))) return null;
    const b = clipRect(rectOf(el), el);
    return b && onTop(el, b) ? b : null;
  };

  const iconFont = el => ICON_FONT.test(cs(el).fontFamily.split(",")[0]); // only the primary font: stacks end in "Segoe UI Symbol"
  const kind = el => {
    const tag = el.tagName, role = el.getAttribute("role");
    if (tag === "INPUT") {
      const t = (el.type || "text").toLowerCase();
      if (t === "hidden") return null;
      if (t === "checkbox" || t === "radio") return "checkbox";
      if (["submit", "button", "reset", "image", "file", "color"].includes(t)) return "button";
      return t === "range" ? "other" : "input";
    }
    if (tag === "TEXTAREA") return "input";
    if (tag === "SELECT" || tag === "BUTTON" || tag === "SUMMARY") return "button";
    if (tag === "A" && el.hasAttribute("href")) return "link";
    if (el.isContentEditable && !up(el)?.isContentEditable) return "input";
    return { button: "button", link: "link", checkbox: "checkbox", switch: "checkbox", radio: "checkbox",
             menuitemcheckbox: "checkbox", menuitemradio: "checkbox", textbox: "input", searchbox: "input",
             combobox: "input", spinbutton: "input", menuitem: "menu", tab: "menu", option: "menu",
             treeitem: "menu", slider: "other" }[role] || null;
  };
  // Text a form control draws itself (not text nodes); other controls show the visible words inside them.
  const fieldText = el => {
    if (el.tagName === "INPUT" || el.tagName === "TEXTAREA")
      return (el.type === "password" && el.value ? "" : el.value || el.placeholder || "").trim();
    if (el.tagName === "SELECT") return el.selectedOptions[0]?.text.trim() || "";
    return null;
  };
  const accName = el => {
    const ids = el.getAttribute("aria-labelledby");
    const byId = ids && ids.split(/\s+/).map(i => document.getElementById(i)?.textContent.trim()).filter(Boolean).join(" ");
    const name = el.getAttribute("aria-label") || byId || el.getAttribute("title") ||
      el.querySelector("img[alt]")?.alt || el.querySelector("svg title")?.textContent || el.alt ||
      (el.textContent || "").trim();
    return name ? name.replace(/\s+/g, " ").trim().slice(0, 100) : null;
  };
  const pseudoIcon = el => !el.children.length && !el.textContent.trim() &&
    ["::before", "::after"].some(p => { const c = getComputedStyle(el, p).content; return c && c !== "none" && c !== "normal"; });
  const isGraphic = el => {
    const tag = el.tagName;
    if (tag === "svg") return !up(el)?.closest?.("svg");
    if (tag === "IMG") return el.complete && el.naturalWidth > 0;
    if (tag === "VIDEO") return el.readyState >= 2 || !!el.poster;
    if (tag === "CANVAS" || el.getAttribute("role") === "img") return true;
    if (!el.children.length && el.textContent.trim()) return iconFont(el) || isPUA(el.textContent);
    return pseudoIcon(el) || (/url\(/.test(cs(el).backgroundImage) && !el.textContent.trim());
  };
  const containsGraphic = el => isGraphic(el) || [...el.querySelectorAll("*")].some(c => isGraphic(c) || c.shadowRoot);

  // Text: visible words, grouped into lines like OCR does. Computed first: controls take their text from it.
  const transform = (s, t) => t === "uppercase" ? s.toUpperCase() : t === "lowercase" ? s.toLowerCase()
    : t === "capitalize" ? s.replace(/(^|\s)(\S)/g, (m, a, c) => a + c.toUpperCase()) : s;
  const blockOf = el => { while (el && cs(el).display === "inline") el = up(el); return el; };
  const words = [], range = document.createRange();
  for (const node of texts) {
    const p = up(node);
    if (!p || p.nodeType !== 1 || !shown(p) || iconFont(p) || isPUA(node.data) || p.closest("select")) continue;
    const s = cs(p), passThrough = s.pointerEvents === "none";
    if (/^rgba\(.*, 0\)$/.test(s.color) && s.webkitBackgroundClip !== "text" && s.backgroundClip !== "text") continue;
    const rectsOf = (a, z) => { range.setStart(node, a); range.setEnd(node, z);
                                return [...range.getClientRects()].filter(r => r.width >= 1 && r.height >= 4); };
    for (const m of node.data.matchAll(/\S+/g)) {
      let pieces = [[m.index, m.index + m[0].length]];
      if (rectsOf(...pieces[0]).length > 1) {  // split where the characters move to the next line
        pieces = [];
        for (let i = m.index, top = null; i < m.index + m[0].length; i++) {
          const r = rectsOf(i, i + 1)[0];
          if (!r) continue;
          if (top === null || Math.abs(r.top - top) > r.height / 2) { pieces.push([i, i + 1]); top = r.top; }
          else pieces[pieces.length - 1][1] = i + 1;
        }
      }
      for (const [a, z] of pieces) {
        const r = rectsOf(a, z)[0];
        const b = r && clipRect(r, node);
        if (!b || b[2] - b[0] < 0.6 * r.width) continue; // missing or mostly cut off
        const t = deepHit((b[0] + b[2]) / 2, (b[1] + b[3]) / 2);
        if (!t || !(within(t, p) || (passThrough && within(p, t)))) continue;
        const sp = a > m.index ? false : m.index > 0 || spaceBefore.get(node);
        words.push({ b, t: transform(node.data.slice(a, z), s.textTransform), sp, block: blockOf(p) });
      }
    }
  }
  // Words join a line on the same baseline; within one block up to ~half a line height apart, across blocks
  // (table cells, flex items) only at a normal word gap. A space goes where the source had whitespace.
  const toLines = ws => {
    const lines = [];
    for (const w of [...ws].sort((a, c) => a.b[0] - c.b[0])) {
      const h = w.b[3] - w.b[1], cy = (w.b[1] + w.b[3]) / 2;
      const line = lines.find(l => {
        const lh = l.b[3] - l.b[1], gap = w.b[0] - l.b[2];
        return Math.abs(cy - (l.b[1] + l.b[3]) / 2) < 0.3 * Math.min(h, lh) &&
          Math.abs(h - lh) < 0.35 * Math.max(h, lh) && gap > -0.3 * h && gap < (l.block === w.block ? 0.6 : 0.3) * h;
      });
      if (line) {
        line.t += (w.sp || w.b[0] - line.b[2] > 0.25 * h ? " " : "") + w.t;
        line.b = [line.b[0], Math.min(line.b[1], w.b[1]), Math.max(line.b[2], w.b[2]), Math.max(line.b[3], w.b[3])];
        line.block = w.block;
      } else lines.push({ b: [...w.b], t: w.t, block: w.block });
    }
    return lines;
  };
  const lines = toLines(words);
  // A control's words (its label, a badge, a count) read as one string when they share a row; "\n" otherwise.
  const rowText = ws => {
    if (!ws.length) return "";
    const cys = ws.map(w => (w.b[1] + w.b[3]) / 2), h = Math.min(...ws.map(w => w.b[3] - w.b[1]));
    if (Math.max(...cys) - Math.min(...cys) > h / 2) return "\n";
    const xs = [...ws].sort((a, c) => a.b[0] - c.b[0]);
    return xs.map((w, i) => (i && (w.sp || w.b[0] - xs[i - 1].b[2] > 0.25 * h) ? " " : "") + w.t).join("");
  };
  const out = [], interactive = new Set(), kept = [];
  const fmt = b => b.map((v, i) => +(v / (i % 2 ? H : W)).toFixed(5));
  const iou = (a, b) => {
    const iw = Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0]));
    const ih = Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));
    const u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih;
    return u > 0 ? (iw * ih) / u : 0;
  };

  // Interactables, outermost first; an inner one with the same box as a kept one is the same target.
  for (const el of els) {
    const k = kind(el);
    const b = k && box(el);
    if (!b) continue;
    interactive.add(el);
    if (kept.some(o => iou(o, b) > 0.9)) continue;
    kept.push(b);
    const inside = words.filter(w => w.b[0] >= b[0] - 1 && w.b[2] <= b[2] + 1 && w.b[1] >= b[1] - 1 && w.b[3] <= b[3] + 1);
    let text = fieldText(el) ?? rowText(inside), type = k, caption = null;
    if (!text && (k === "button" || k === "link" || k === "menu") && b[2] - b[0] <= ICON_BUTTON && b[3] - b[1] <= ICON_BUTTON &&
        containsGraphic(el)) {
      type = "icon"; caption = accName(el);
    }
    if (text.includes("\n") || el.getClientRects().length > 1) text = ""; // multi-line: the text lines carry it
    out.push({ type, bbox: fmt(b), interactable: true, text: text || null, caption,
               source: "dom:" + (el.getAttribute("role") || el.tagName.toLowerCase()) });
  }
  // Inside a button-sized interactable (not a big card link): the icon is part of that control.
  const inControl = el => { for (let n = el; n; n = up(n)) if (interactive.has(n)) { const r = n.getBoundingClientRect(); return r.height <= ICON_BUTTON && r.width <= 320; } return false; };

  // Graphics: icons (small) and images (large).
  for (const el of els) {
    if (!isGraphic(el)) continue;
    const b = box(el);
    if (!b) continue;
    const small = b[2] - b[0] <= ICON && b[3] - b[1] <= ICON;
    if (small && inControl(el)) continue;
    if (kept.some(o => iou(o, b) > 0.9)) continue; // a logo or banner that fills its link is that link
    if (!small && el.tagName !== "svg" && el.textContent.trim()) continue; // a section with a background photo
    out.push({ type: small ? "icon" : "image", bbox: fmt(b), interactable: false, text: null,
               caption: small ? accName(el) : null, source: "dom:" + el.tagName.toLowerCase() });
  }

  for (const l of lines) {
    const b = [Math.max(l.b[0], 0), Math.max(l.b[1], 0), Math.min(l.b[2], W), Math.min(l.b[3], H)];
    out.push({ type: "text", bbox: fmt(b), interactable: false, text: l.t, caption: null, source: "dom:text" });
  }
  return out;
}
