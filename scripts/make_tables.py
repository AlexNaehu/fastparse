"""Turn eval results JSON into the report's LaTeX tables.

    python scripts/make_tables.py stages results/phase1/omniparser_v2_cpu_*.json
    python scripts/make_tables.py compare --split test results/**/*.json

stages : per-stage breakdown (median ms, share of total) for one run, by complexity.
compare: one row per pipeline, the latest run per (pipeline, device): CPU ms, GPU ms,
         detector mAP@0.5, small-element recall, OCR CER, icon label accuracy, size.
"""
import argparse
import glob
import json
from pathlib import Path

TOP = ["preprocess", "ocr", "detector", "merge", "caption", "postprocess"]
NAMES = {"preprocess": "Pre-processing", "ocr": "OCR", "ocr.det": "\\quad text finding",
         "ocr.rec": "\\quad text reading", "detector": "Detector", "merge": "Merge boxes",
         "caption": "Icon captioner", "caption.generate": "\\quad generation", "postprocess": "Post-processing",
         "total": "\\textbf{Total}", "annotate": "Set-of-marks overlay (optional)"}


def load(patterns: list[str]) -> list[dict]:
    files = sorted({f for p in patterns for f in glob.glob(p, recursive=True) if f.endswith(".json")})
    out = []
    for f in files:
        d = json.loads(Path(f).read_text())
        if "pipeline" in d and "env" in d:
            d["_file"] = f
            out.append(d)
    return out


def stages(run: dict) -> str:
    sp = run["speed"]
    groups = [g for g in ("simple", "medium", "busy") if g in sp["by_complexity"]]
    # Share of time = stage time summed over screenshots / total time summed (medians are not additive).
    summed_total = sum(r["ms"]["total"] for r in sp["per_image"])
    rows = []
    for s in ["preprocess", "ocr", "ocr.det", "ocr.rec", "detector", "merge", "caption", "caption.generate",
              "postprocess", "total", "annotate"]:
        if s not in sp["overall"]:
            continue
        med = sp["overall"][s]["median"]
        summed = sum(r["ms"].get(s, 0) for r in sp["per_image"])
        share = "" if s in ("total", "annotate") else f"{100 * summed / summed_total:.0f}\\%"
        cells = [f"{sp['by_complexity'][g].get(s, {}).get('median', 0):,.0f}" for g in groups]
        rows.append(f"{NAMES.get(s, s)} & {med:,.0f} & {share} & " + " & ".join(cells) + " \\\\")
    env = run["env"]
    hw = env.get("gpu") or env["cpu"]
    n = len(sp["per_image"])
    head = " & ".join(f"{g.capitalize()} (n={sum(r['complexity'] == g for r in sp['per_image'])})" for g in groups)
    return "\n".join([
        f"% {run['pipeline']} on {hw}, {n} screenshots ({run['split']}), file {run['_file']}",
        "\\begin{tabular}{|l|r|r|" + "r|" * len(groups) + "}", "\\hline",
        f"\\textbf{{Stage}} & \\textbf{{Median ms}} & \\textbf{{Share of time}} & {head} \\\\ \\hline",
        *rows, "\\hline", "\\end{tabular}"])


def compare(runs: list[dict], split: str) -> str:
    latest: dict[tuple, dict] = {}
    for r in runs:
        if r.get("split") != split:
            continue
        dev = "gpu" if r["device"].startswith("cuda") else "cpu"
        key = (r["pipeline"], dev)
        if key not in latest or r["time"] > latest[key]["time"]:
            latest[key] = r
    pipes = sorted({p for p, _ in latest}, key=lambda p: (p != "omniparser_v2", p))

    def ms(p, dev):
        r = latest.get((p, dev))
        return f"{r['speed']['overall']['total']['median']:,.0f}" if r and "speed" in r else "--"

    def acc(p, section, key, fmt="{:.3f}"):
        r = latest.get((p, "cpu")) or latest.get((p, "gpu"))
        return fmt.format(r[section][key]) if r and section in r and key in r[section] else "--"

    def size(p):
        r = latest.get((p, "cpu")) or latest.get((p, "gpu"))
        return f"{r['model_size_mb']['total']:,.0f}" if r else "--"

    rows = [f"{p.replace('_', '\\_')} & {ms(p, 'cpu')} & {ms(p, 'gpu')} & {acc(p, 'detector', 'mAP@0.5')} & "
            f"{acc(p, 'detector', 'recall_small@0.5')} & {acc(p, 'ocr', 'CER')} & "
            f"{acc(p, 'icons', 'label_accuracy')} & {size(p)} \\\\" for p in pipes]
    return "\n".join([
        f"% latest run per (pipeline, device), split={split}",
        "\\begin{tabular}{|l|r|r|r|r|r|r|r|}", "\\hline",
        "\\textbf{Version} & \\textbf{CPU ms} & \\textbf{GPU ms} & \\textbf{mAP@0.5} & \\textbf{Small recall} & "
        "\\textbf{OCR CER} & \\textbf{Icon acc.} & \\textbf{Size MB} \\\\ \\hline",
        *rows, "\\hline", "\\end{tabular}"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table", choices=["stages", "compare"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    runs = load(args.files)
    if not runs:
        raise SystemExit("no result files matched")
    if args.table == "stages":
        for r in runs:
            if "speed" in r:
                print(stages(r) + "\n")
    else:
        print(compare(runs, args.split))


if __name__ == "__main__":
    main()
