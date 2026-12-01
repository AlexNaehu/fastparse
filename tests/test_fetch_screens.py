import io
import json
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

import fetch_screens  # noqa: E402
from fetch_screens import extract_screenparse, host_of, indexable, is_test_site, read_test_sites, unselected_rows  # noqa: E402

WORDS = frozenset({"python", "amazon", "netlify"})


def test_is_test_site_matches_any_host_label():
    assert is_test_site("docs.python.org", WORDS)
    assert is_test_site("amazon.co.uk", WORDS)
    assert is_test_site("foo.netlify.app", WORDS)


def test_is_test_site_needs_a_whole_label():
    assert not is_test_site("pineapple.com", WORDS)
    assert not is_test_site("example.org", WORDS)


def test_host_of_lowercases_and_drops_www():
    assert host_of("https://WWW.Amazon.co.uk/x?y=1") == "amazon.co.uk"
    assert is_test_site(host_of("https://www.amazon.co.uk"), read_test_sites())


def test_unselected_datasets_keep_their_rows():
    old = [{"id": "os_atlas/a", "dataset": "os_atlas"}, {"id": "omniact/b", "dataset": "omniact"}]
    kept = unselected_rows(old, ["screenparse"])
    assert kept["os_atlas"] == [old[0]] and kept["omniact"] == [old[1]]
    assert "screenparse" not in kept


def test_read_test_sites_ignores_comment_lines(tmp_path):
    f = tmp_path / "sites.txt"
    f.write_text("# amazon python\nstripe\n")
    assert read_test_sites(f) == {"stripe"}


def test_extract_screenparse_skips_unsafe_ids_and_bad_images(tmp_path):
    root = tmp_path / "root"
    (root / "train").mkdir(parents=True)
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "PNG")
    png = buf.getvalue()
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, "GIF")
    gif = buf.getvalue()
    rows = [("good", png, "https://www.Example.com/x"), ("../evil", png, "https://a.com"),
            ("/abs/evil", png, "https://b.com"), ("broken", b"not an image", "https://c.com"),
            ("anim", gif, "https://d.com")]
    pq.write_table(pa.table({"id": [r[0] for r in rows], "image": [{"bytes": r[1]} for r in rows],
                             "url": [r[2] for r in rows]}), root / "train" / "000000.parquet")
    extract_screenparse(root)
    assert sorted(p.name for p in root.iterdir() if p.is_file()) == ["good.png", "hosts.json"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["root"]
    assert json.loads((root / "hosts.json").read_text()) == {"good.png": "example.com"}


def test_indexable():
    assert not indexable("docs.python.org", WORDS)
    assert not indexable("hf.co", read_test_sites())
    assert not indexable("", WORDS)
    assert indexable("example.org", WORDS)


def _png(color):
    buf = io.BytesIO()
    Image.new("RGB", (400, 300), color).save(buf, "PNG")
    return buf.getvalue()


def test_main_filters_screenparse_at_index_time(tmp_path, monkeypatch):
    out, sp = tmp_path / "out", tmp_path / "out" / "screenparse"
    sp.mkdir(parents=True)
    (out / "os_atlas").mkdir()
    (out / "os_atlas" / ".done").touch()
    (sp / ".done").touch()
    hosts = {"a.png": "example.org", "b.png": "docs.python.org", "c.png": ""}
    for i, name in enumerate(hosts):
        (sp / name).write_bytes(_png((i, i, i)))
    (sp / "hosts.json").write_text(json.dumps(hosts))
    sites = tmp_path / "sites.txt"
    sites.write_text("python\n")
    monkeypatch.setattr(fetch_screens, "read_test_sites", lambda: read_test_sites(sites))

    def run(*datasets):
        monkeypatch.setattr(sys, "argv", ["fetch_screens.py", "--out", str(out), "--datasets", *datasets])
        fetch_screens.main()
        return [json.loads(line)["id"] for line in (out / "index.jsonl").read_text().splitlines()]

    assert run("screenparse") == ["screenparse/a"]
    sites.write_text("python\nexample\n")
    assert run("os_atlas") == []
