"""One-time conversion of the raw fetched FIDE Laws of Chess text into
markdown with real headers, so app/ingest.py's header-based chunking
works on it unchanged.
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent.parent / "data" / "chess-rules" / "raw_fide_laws.txt"
DST = Path(__file__).resolve().parent.parent.parent / "data" / "chess-rules" / "fide-laws-of-chess.md"

HEADER_PATTERNS = [
    (re.compile(r"^(Article \d+: .+)$"), "##"),
    (re.compile(r"^(Appendix [A-Z]\. .+)$"), "##"),
    (re.compile(r"^(Guidelines [IVX]+\. .+)$"), "##"),
    (re.compile(r"^(Glossary of Terms.*)$"), "##"),
    (re.compile(r"^(0\.\d .+)$"), "##"),
]


def convert():
    lines = SRC.read_text().split("\n")
    out = ["# FIDE Laws of Chess (2023)\n"]
    for line in lines:
        matched = False
        for pattern, level in HEADER_PATTERNS:
            if pattern.match(line.strip()):
                out.append(f"\n{level} {line.strip()}\n")
                matched = True
                break
        if not matched:
            out.append(line)
    DST.write_text("\n".join(out))
    print(f"Wrote {DST}")


if __name__ == "__main__":
    convert()
