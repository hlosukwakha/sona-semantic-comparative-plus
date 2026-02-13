from __future__ import annotations
from pathlib import Path
import re
import pdfplumber

def extract_text_from_pdf(pdf_path: Path) -> str:
    pages = []
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return "\n".join(pages)

def normalize_text(text: str, keep_newlines: bool = False) -> str:
    # keep original case for NER heuristics; only normalize whitespace/newlines
    if keep_newlines:
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()

    text = text.lower()
    text = re.sub(r"[^a-z\s\-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text
