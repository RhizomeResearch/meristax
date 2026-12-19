"""Exercise public Markdown in page order, with optional live qualification in a separate run."""

import importlib.util
import os
import re
import shlex
from dataclasses import dataclass
from importlib.metadata import metadata, version
from pathlib import Path

import pytest
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED = (
    "docs/designs/",
    "docs/dev/",
)
NETWORK_ENV = "MERISTAX_DOCS_NETWORK"
_FENCE_OPEN = re.compile(r"^(?P<indent> *)(?P<fence>`{3,})python(?P<info>[^`]*)$")
_TAG = re.compile(r"^docs-test:(?P<name>[a-z]+)(?:=(?P<value>\S+))?$")


@dataclass(frozen=True)
class Block:
    line: int
    code: str
    network: bool
    skip: bool
    requires: tuple[str, ...]


def _blocks(page: Path, *, qualification: bool = False) -> list[Block]:
    lines = page.read_text().splitlines()
    blocks = []
    index = 0
    while index < len(lines):
        opening = _FENCE_OPEN.match(lines[index])
        index += 1
        if opening is None:
            continue
        indent = len(opening["indent"])
        closing = opening["indent"] + opening["fence"]
        start = index
        while index < len(lines) and lines[index].rstrip() != closing:
            index += 1
        if index == len(lines):
            raise ValueError(f"{page}:{start}: unterminated python fence")
        body = [line[indent:] for line in lines[start:index]]
        index += 1

        network = skip = False
        requires: tuple[str, ...] = ()
        for word in opening["info"].split():
            tag = _TAG.match(word)
            if tag is None:
                raise ValueError(f"{page}:{start}: unknown fence tag {word!r}")
            if tag["name"] == "network" and tag["value"] is None:
                network = True
            elif tag["name"] == "skip" and tag["value"] is None:
                skip = True
            elif tag["name"] == "requires" and tag["value"]:
                requires = tuple(tag["value"].split(","))
            else:
                raise ValueError(f"{page}:{start}: unknown fence tag {word!r}")
        if (network or skip) and not qualification:
            raise ValueError(
                f"{page}:{start}: only offline examples belong in public docs"
            )
        # Leading newlines keep traceback line numbers equal to the Markdown file's.
        code = "\n" * start + "\n".join(body) + "\n"
        blocks.append(Block(start + 1, code, network, skip, requires))
    return blocks


def _qualification_pages() -> dict[Path, Path]:
    checks = {}
    for page in (ROOT / "docs/dev/qualification").glob("*.md"):
        if not _blocks(page, qualification=True):
            continue
        source = re.search(r"\[guide\]\(([^)]+)\)", page.read_text())
        assert source is not None, page
        guide = (page.parent / source[1]).resolve()
        assert guide.is_file() and guide not in checks
        checks[guide] = page
    return checks


QUALIFICATIONS = _qualification_pages()


PUBLIC_PAGES = [
    ROOT / "README.md",
    *sorted((ROOT / "examples").rglob("*.md")),
    *sorted(
        page
        for page in (ROOT / "docs").rglob("*.md")
        if not page.relative_to(ROOT).as_posix().startswith(EXCLUDED)
    ),
]


def _pages() -> list[Path]:
    return [
        page
        for page in PUBLIC_PAGES
        if _blocks(page)
        or (page in QUALIFICATIONS and os.environ.get(NETWORK_ENV) == "1")
    ]


def _skip_reason(block: Block) -> str | None:
    if block.skip:
        return "marked docs-test:skip"
    if block.network and os.environ.get(NETWORK_ENV) != "1":
        return f"downloads weights; set {NETWORK_ENV}=1"
    missing = [
        name for name in block.requires if importlib.util.find_spec(name) is None
    ]
    if missing:
        return f"requires {', '.join(missing)}"
    return None


@pytest.mark.parametrize(
    "page", _pages(), ids=lambda page: page.relative_to(ROOT).as_posix()
)
def test_page_examples_run(page, tmp_path, monkeypatch, request):
    # Examples read repository assets by their checkout-relative path but write into the temporary directory.
    (tmp_path / "docs").symlink_to(ROOT / "docs")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    namespace = {"__name__": "__docs__"}
    skipped = []
    ran = 0
    sources = [(page, _blocks(page))]
    if os.environ.get(NETWORK_ENV) == "1":
        if page in QUALIFICATIONS:
            extra = QUALIFICATIONS[page]
            sources.append((extra, _blocks(extra, qualification=True)))
    else:
        request.getfixturevalue("offline_example")
    for source, blocks in sources:
        for block in blocks:
            reason = _skip_reason(block)
            if reason is not None:
                if source == page and os.environ.get("MERISTAX_DOCS_STRICT") == "1":
                    pytest.fail(f"{page}:{block.line}: {reason}")
                skipped.append(f"line {block.line}: {reason}")
                continue
            exec(compile(block.code, str(source), "exec"), namespace)  # noqa: S102
            ran += 1
    if ran == 0:
        pytest.skip("; ".join(skipped))


def test_fence_tags_control_blocks(tmp_path):
    page = tmp_path / "page.md"
    page.write_text(
        "```python docs-test:network docs-test:requires=optax,auxinax\nx = 1\n```\n- item\n  ```python\n  y = 2\n  ```"
    )
    with pytest.raises(ValueError, match="only offline"):
        _blocks(page)
    blocks = _blocks(page, qualification=True)
    assert [(b.line, b.network, b.skip, b.requires) for b in blocks] == [
        (2, True, False, ("optax", "auxinax")),
        (6, False, False, ()),
    ]
    assert blocks[1].code.strip() == "y = 2"
    assert blocks[1].code.count("\n") == 6


def test_unknown_fence_tag_is_rejected(tmp_path):
    page = tmp_path / "page.md"
    page.write_text("```python docs-test:netwrk\nx = 1\n```\n")
    with pytest.raises(ValueError, match="unknown fence tag"):
        _blocks(page)


def test_public_install_commands_and_script_paths():
    """Check release commands against the candidate environment without running pip."""
    for page in PUBLIC_PAGES:
        for shell in re.findall(
            r"^```(?:bash|sh)\n(.*?)^```", page.read_text(), re.MULTILINE | re.DOTALL
        ):
            for line in shell.replace("\\\n", " ").splitlines():
                args = shlex.split(line, comments=True)
                if not args:
                    continue
                if "install" in args:
                    for arg in args[args.index("install") + 1 :]:
                        if arg in {"--python", ".venv-recovery/bin/python"}:
                            continue
                        requirement = Requirement(arg)
                        if requirement.name == "meristax":
                            extras = metadata("meristax").get_all("Provides-Extra")
                            assert requirement.extras.issubset(extras), page
                        if (
                            requirement.name == "meristax"
                            or os.environ.get("MERISTAX_DOCS_STRICT") == "1"
                        ):
                            assert version(requirement.name) in requirement.specifier, (
                                page
                            )
                for path in args:
                    if path.endswith(".py"):
                        assert (ROOT / path).is_file(), page
