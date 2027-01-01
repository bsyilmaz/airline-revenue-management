"""Copy generated result tables into the READMEs, or fail with --check if they differ."""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOCK = re.compile(r"(<!-- results:(\w+) -->\n).*?(<!-- /results -->)", re.DOTALL)


def render(text: str) -> str:
    def fill(match: re.Match[str]) -> str:
        table = (ROOT / "benchmarks/results" / f"{match[2]}.md").read_text(encoding="utf-8")
        return match[1] + table + match[3]

    return BLOCK.sub(fill, text)


def main() -> int:
    stale = []
    for path in sorted(ROOT.glob("README*.md")):
        current = path.read_text(encoding="utf-8")
        wanted = render(current)
        if wanted != current:
            stale.append(path.name)
            if "--check" not in sys.argv:
                path.write_text(wanted, encoding="utf-8", newline="\n")
    if stale and "--check" in sys.argv:
        print("stale result tables in:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
