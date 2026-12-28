"""Fill the generated tables of results/m3_diagnosis/REPORT.md.

A block in REPORT.md reads

    <!-- embed b2/b2_tables.md :: Section one | Section two -->
    ... (replaced) ...
    <!-- /embed -->

and is replaced by the named sections of the file (path relative to results/m3_diagnosis/),
headings demoted by one level. Nothing in the blocks is typed by hand.

python scripts/embed_report_tables.py
"""

import re
from pathlib import Path

OUT = Path(__file__).parents[1] / "results" / "m3_diagnosis"
BLOCK = re.compile(r"<!-- embed (?P<file>\S+) :: (?P<names>.*?) -->\n.*?<!-- /embed -->", re.S)


def sections(text: str, names: list[str]) -> str:
    lines, found, keep, level = text.splitlines(), [], False, 0
    for line in lines:
        heading = re.match(r"(#+) (.*)", line)
        if heading:
            depth, title = len(heading.group(1)), heading.group(2).strip()
            if title in names:
                keep, level = True, depth
            elif keep and depth <= level:
                keep = False
            if keep:
                found.append("#" + line)
                continue
        if keep:
            found.append(line)
    missing = [n for n in names if not any(f.lstrip("#").strip() == n for f in found)]
    if missing:
        raise SystemExit(f"sections not found: {missing}")
    return "\n".join(found).strip() + "\n"


def main() -> None:
    path = OUT / "REPORT.md"
    text = path.read_text(encoding="utf-8")

    def fill(m: re.Match) -> str:
        body = sections((OUT / m["file"]).read_text(encoding="utf-8"), m["names"].split(" | "))
        return f"<!-- embed {m['file']} :: {m['names']} -->\n{body}<!-- /embed -->"

    path.write_text(BLOCK.sub(fill, text), encoding="utf-8")
    print(f"updated {path}")


if __name__ == "__main__":
    main()
