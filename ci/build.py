"""Build the sdist and the wheel with flit_core's PEP 517 hooks, without build isolation (nothing else from PyPI),
or print the release notes of a version from CHANGELOG.md.

    python ci/build.py dist                 # dist/<name>-<version>.tar.gz and -py3-none-any.whl
    python ci/build.py --notes 0.1.0        # the CHANGELOG section of that version

SOURCE_DATE_EPOCH (the commit time in CI) makes the archives reproducible.
"""

from __future__ import annotations

import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def notes(version: str) -> str:
    with open(os.path.join(ROOT, "CHANGELOG.md"), encoding="utf-8") as f:
        text = f.read()
    m = re.search(rf"^## \[?{re.escape(version)}\]?[^\n]*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    if not m:
        raise SystemExit(f"CHANGELOG.md has no section for {version}")
    return m.group(1).strip()


def build(out: str) -> list[str]:
    from flit_core import buildapi
    os.chdir(ROOT)
    os.makedirs(out, exist_ok=True)
    return [buildapi.build_sdist(out), buildapi.build_wheel(out)]


def main(argv: list[str]) -> int:
    if len(argv) == 2 and argv[0] == "--notes":
        print(notes(argv[1]))
        return 0
    out = os.path.abspath(argv[0] if argv else "dist")
    for name in build(out):
        print(os.path.join(out, name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
