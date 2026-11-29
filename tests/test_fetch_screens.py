import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "experiments" / "icon_captioner"))

from fetch_screens import host_of, is_test_site, read_test_sites, unselected_rows  # noqa: E402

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


def test_read_test_sites_ignores_comment_lines():
    words = read_test_sites()
    assert "python" in words and "in" not in words and "the" not in words
