"""Public links must work from a checkout before the portal normalizes them."""

import json
import re
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
PAGES = [
    *ROOT.glob("*.md"),
    *(p for name in ("docs", "examples", "src") for p in (ROOT / name).rglob("*.md")),
]
FENCE = re.compile(r"^ *(\x60{3,}|~{3,})[^\n]*\n.*?^ *\1\s*$", re.MULTILINE | re.DOTALL)
LINK = re.compile(r"\]\(([^ )\n]+)(?: \"[^\"]*\")?\)")


@cache
def _prose(page):
    return FENCE.sub("", page.read_text())


@cache
def _anchors(page):
    text = _prose(page)
    result = set(re.findall(r'<a (?:id|name)="([^"]+)"', text))
    for title in re.findall(r"^#{1,6} +(.+)$", text, re.MULTILINE):
        title = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", title)
        slug = re.sub(r"[^\w -]", "", title.lower()).strip().replace(" ", "-")
        candidate = slug
        i = 1
        while candidate in result:
            candidate = f"{slug}-{i}"
            i += 1
        result.add(candidate)
    return result


@pytest.mark.parametrize("page", sorted(PAGES), ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links(page):
    for target in LINK.findall(_prose(page)):
        url = urlsplit(target.strip("<>"))
        if url.scheme or url.netloc:
            continue
        dest = (page.parent / unquote(url.path)).resolve() if url.path else page
        assert dest.exists(), target
        if url.fragment and dest.suffix == ".md":
            assert unquote(url.fragment) in _anchors(dest), target


def test_redirect_targets_are_public():
    redirects = json.loads((DOCS / "redirects.json").read_text())
    for previous, target in redirects.items():
        assert not (DOCS / previous).exists(), previous
        assert target not in redirects
        assert target.split("/")[0] not in {"dev", "designs"}
        assert (DOCS / target).is_file()


def test_public_guides_are_reachable_from_the_index():
    unvisited = {
        page
        for page in DOCS.rglob("*.md")
        if page.relative_to(DOCS).parts[0] not in {"dev", "designs"}
    }
    pending = [DOCS / "index.md"]
    while pending:
        page = pending.pop()
        if page not in unvisited:
            continue
        unvisited.remove(page)
        for target in LINK.findall(_prose(page)):
            link = urlsplit(target.strip("<>"))
            if not link.scheme and not link.netloc and link.path.endswith(".md"):
                pending.append((page.parent / unquote(link.path)).resolve())
    assert not unvisited


def test_documentation_paths_in_designs_and_notice_exist():
    # Companion repositories also use docs/designs/ for their own specifications.
    for page in [ROOT / "NOTICE", *(DOCS / "designs").glob("*.md")]:
        paths = re.findall(r"(?<![\w./-])docs/(?!designs/)([\w./-]+)", _prose(page))
        for path in paths:
            assert (DOCS / path).exists(), (page.name, path)
