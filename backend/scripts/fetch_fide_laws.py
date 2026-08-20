"""Downloads the current FIDE Laws of Chess PDF from FIDE's official site
and extracts it to data/chess-rules/raw_fide_laws.txt, then runs
convert_fide_to_markdown.py on the result.

The text itself is FIDE's copyrighted work, so it isn't bundled in this
repo. Run this script to fetch your own local copy before ingestion.
"""

import re
import sys
from pathlib import Path

import requests
from pypdf import PdfReader

FIDE_PDF_URL = "https://rcc.fide.com/wp-content/uploads/2022/12/20230101Laws-of-Chess.pdf"

DATA_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "chess-rules"
PDF_PATH = DATA_DIR / "fide-laws-of-chess.pdf"
RAW_TXT_PATH = DATA_DIR / "raw_fide_laws.txt"

# Repeated running headers/footers the PDF puts on every page; these
# aren't part of the rules text and would otherwise pollute chunks.
NOISE_LINE_PATTERNS = [
    re.compile(r"^\s*\d+\s*$"),  # bare page numbers
    re.compile(r"^\s*FIDE Laws of Chess.*\d{4}\s*$", re.IGNORECASE),
    re.compile(r"^\s*Page \d+ of \d+\s*$", re.IGNORECASE),
    re.compile(r"^.*\.{5,}\s*\d+\s*$"),  # table-of-contents lines (dot leaders + page number)
]


def download_pdf() -> bytes:
    print(f"Downloading {FIDE_PDF_URL} ...")
    resp = requests.get(FIDE_PDF_URL, timeout=30)
    resp.raise_for_status()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PDF_PATH.write_bytes(resp.content)
    print(f"  saved {len(resp.content)} bytes to {PDF_PATH}")
    return resp.content


def extract_text() -> str:
    reader = PdfReader(str(PDF_PATH))
    pages_text = []
    for page in reader.pages:
        text = page.extract_text() or ""
        lines = [
            line for line in text.split("\n")
            if not any(p.match(line) for p in NOISE_LINE_PATTERNS)
        ]
        pages_text.append("\n".join(lines))
    full = "\n\n".join(pages_text)
    # Collapse runs of blank lines left behind by stripped noise lines.
    full = re.sub(r"\n{3,}", "\n\n", full)
    return full.strip() + "\n"


def main():
    download_pdf()
    print("Extracting text...")
    text = extract_text()
    RAW_TXT_PATH.write_text(text, encoding="utf-8")
    print(f"  wrote {len(text)} chars to {RAW_TXT_PATH}")

    print("Converting to markdown...")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import convert_fide_to_markdown
    convert_fide_to_markdown.convert()


if __name__ == "__main__":
    main()
