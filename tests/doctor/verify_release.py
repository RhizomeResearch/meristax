"""Check documentation impact, source archive headers and packaged skills before release."""

import argparse
import gzip
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib
import zipfile

CLI = ("uvx", "library-skills==0.0.22")


def check_impact(paths: list[str], description: str) -> None:
    if not any(
        p.startswith("docs/designs/")
        or (p.startswith("src/") and p.endswith((".py", ".pyi")))
        for p in paths
    ):
        return
    if any(
        p.startswith("examples/")
        or (p.startswith("docs/") and not p.startswith(("docs/designs/", "docs/dev/")))
        or p == "README.md"
        or p.endswith("/EGM.md")
        or "/.agents/skills/" in p
        for p in paths
    ):
        return
    if not re.search(r"^Documentation impact:[ \t]+\S", description, re.MULTILINE):
        raise SystemExit(
            "Update affected docs, examples, EGM or skills. If none changed, explain "
            "why on a 'Documentation impact: ...' line in the MR description."
        )


def check_sdist(path: pathlib.Path, skill: str, expected: bytes) -> None:
    with tarfile.open(path, "r:gz") as archive, gzip.open(path) as headers:
        # tarfile normalizes GNU and POSIX entries. Check the original magic
        # and version on both the optional extended header and the member.
        for member in archive:
            header = member.offset_data - tarfile.BLOCKSIZE
            for offset in sorted({member.offset, header}):
                headers.seek(offset + 257)
                if headers.read(8) != tarfile.POSIX_MAGIC:
                    raise SystemExit(f"{path}: non-PAX tar header for {member.name!r}")

        source = archive.extractfile(skill)
        if source is None or source.read() != expected:
            raise SystemExit(f"{path}: packaged skill differs from source")


def check_wheel(path: pathlib.Path, skill: str, expected: bytes) -> None:
    with zipfile.ZipFile(path) as wheel:
        files = [
            p
            for p in wheel.namelist()
            if ("/.agents/" in p and not p.endswith("/")) or p.endswith("EGM.md")
        ]
        if files != [skill] or wheel.read(skill) != expected:
            raise SystemExit(f"{path}: expected only {skill} matching the source")


def verify(dist: pathlib.Path, work: pathlib.Path) -> None:
    project = tomllib.loads(pathlib.Path("pyproject.toml").read_text())["project"]
    name, version = project["name"], project["version"]
    skill = f"{name}/.agents/skills/{name}/SKILL.md"
    expected = pathlib.Path("src", skill).read_bytes()
    (wheel,) = dist.glob("*.whl")
    (sdist,) = dist.glob("*.tar.gz")
    check_wheel(wheel, skill, expected)
    check_sdist(sdist, f"{name}-{version}/src/{skill}", expected)

    subprocess.run(
        ["uv", "build", "--no-sources", "--wheel", "--out-dir", work, sdist],
        check=True,
    )
    (rebuilt,) = work.glob("*.whl")
    check_wheel(rebuilt, skill, expected)

    subprocess.run(
        ["uv", "venv", "--python", sys.executable, ".venv"], cwd=work, check=True
    )
    subprocess.run(
        ["uv", "pip", "install", "--no-deps", "--python", ".venv", wheel],
        cwd=work,
        check=True,
    )
    report = json.loads(subprocess.check_output([*CLI, "scan", "--json"], cwd=work))
    (found,) = report["skills"]
    if (
        pathlib.Path(report["target_environment"]).resolve()
        != (work / ".venv").resolve()
        or found["package"] != name
        or found["name"] != name
        or found["version"] != version
        or not found["description"]
        or report["warnings"]
        or report["missing_includes"]
    ):
        raise SystemExit(f"Unexpected library-skills scan: {report}")
    subprocess.run(
        [*CLI, "--skill", name, "--yes", "--no-tool-skill"], cwd=work, check=True
    )
    subprocess.run([*CLI, "--check", "--no-tool-skill"], cwd=work, check=True)
    installed = work / ".agents" / "skills" / name / "SKILL.md"
    if installed.read_bytes() != expected:
        raise SystemExit("Installed skill differs from source")
    if job_id := os.getenv("CI_JOB_ID"):
        digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
        (dist / "verified.env").write_text(
            f"UPSTREAM_JOB_ID={job_id}\n"
            f"UPSTREAM_COMMIT={os.environ['CI_COMMIT_SHA']}\n"
            f"WHEEL_SHA256={digest}\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=pathlib.Path, default=pathlib.Path("dist"))
    args = parser.parse_args()
    if os.getenv("CI_PIPELINE_SOURCE") == "merge_request_event":
        base = os.environ["CI_MERGE_REQUEST_DIFF_BASE_SHA"]
        head = os.environ["CI_COMMIT_SHA"]
        paths = subprocess.check_output(
            ["git", "diff", "--name-only", "-z", base, head, "--"], text=True
        ).split("\0")
        check_impact(paths, os.getenv("CI_MERGE_REQUEST_DESCRIPTION", ""))
    with tempfile.TemporaryDirectory() as work:
        verify(args.dist.resolve(), pathlib.Path(work))


if __name__ == "__main__":
    main()
