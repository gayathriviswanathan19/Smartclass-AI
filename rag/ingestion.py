"""Document validation, multi-format text extraction, cleaning, and safety sanitization."""

from __future__ import annotations

import hashlib
import io
import re
from dataclasses import dataclass
from pathlib import Path

import docx
import pandas as pd
import pymupdf

from core.validation import (
    ValidationError,
    detect_prompt_injection,
    sanitize_untrusted_text,
    validate_document_category,
    validate_upload_file,
)


@dataclass
class ExtractedPage:
    page_number: int
    text: str


@dataclass
class ExtractedDocument:
    safe_filename: str
    original_filename: str
    category: str
    file_type: str
    file_size_bytes: int
    file_hash: str
    pages: list[ExtractedPage]
    injection_warnings: list[str]


def clean_extracted_text(raw_text: str) -> str:
    """Normalize whitespace, line breaks, and strip unsafe characters."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return sanitize_untrusted_text(text)


def extract_document(
    file_bytes: bytes,
    filename: str,
    category: str,
) -> ExtractedDocument:
    """Validate and extract cleaned page-level text from PDF, DOCX, TXT, MD, or CSV."""
    safe_name = validate_upload_file(filename, len(file_bytes))
    validate_document_category(category)
    ext = Path(safe_name).suffix.lower()
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    pages: list[ExtractedPage] = []
    injection_warnings: list[str] = []

    if ext == ".pdf":
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
        try:
            for idx, page in enumerate(doc, start=1):
                raw = page.get_text("text") or ""
                hits = detect_prompt_injection(raw)
                if hits:
                    injection_warnings.extend(hits)
                cleaned = clean_extracted_text(raw)
                if cleaned:
                    pages.append(ExtractedPage(page_number=idx, text=cleaned))
        finally:
            doc.close()

    elif ext == ".docx":
        document = docx.Document(io.BytesIO(file_bytes))
        paragraphs = [p.text for p in document.paragraphs if p.text and p.text.strip()]
        table_lines: list[str] = []
        for tbl in document.tables:
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text.strip()]
                if cells:
                    table_lines.append(" | ".join(cells))
        combined = "\n".join(paragraphs + table_lines)
        hits = detect_prompt_injection(combined)
        if hits:
            injection_warnings.extend(hits)
        cleaned = clean_extracted_text(combined)
        if cleaned:
            pages.append(ExtractedPage(page_number=1, text=cleaned))

    elif ext in {".txt", ".md"}:
        try:
            raw = file_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw = file_bytes.decode("latin-1", errors="replace")
        hits = detect_prompt_injection(raw)
        if hits:
            injection_warnings.extend(hits)
        cleaned = clean_extracted_text(raw)
        if cleaned:
            pages.append(ExtractedPage(page_number=1, text=cleaned))

    elif ext == ".csv":
        df = pd.read_csv(io.BytesIO(file_bytes), dtype=str).fillna("")
        lines = [" | ".join(df.columns.astype(str))]
        for _, row in df.iterrows():
            lines.append(" | ".join(str(v) for v in row.values))
        raw = "\n".join(lines)
        hits = detect_prompt_injection(raw)
        if hits:
            injection_warnings.extend(hits)
        cleaned = clean_extracted_text(raw)
        if cleaned:
            pages.append(ExtractedPage(page_number=1, text=cleaned))

    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(io.BytesIO(file_bytes), dtype=str).fillna("")
        lines = [" | ".join(df.columns.astype(str))]
        for _, row in df.iterrows():
            lines.append(" | ".join(str(v) for v in row.values))
        raw = "\n".join(lines)
        hits = detect_prompt_injection(raw)
        if hits:
            injection_warnings.extend(hits)
        cleaned = clean_extracted_text(raw)
        if cleaned:
            pages.append(ExtractedPage(page_number=1, text=cleaned))

    if not pages:
        raise ValidationError(
            f"No readable text could be extracted from '{safe_name}'."
        )

    return ExtractedDocument(
        safe_filename=safe_name,
        original_filename=Path(filename).name,
        category=category,
        file_type=ext.lstrip("."),
        file_size_bytes=len(file_bytes),
        file_hash=file_hash,
        pages=pages,
        injection_warnings=sorted(set(injection_warnings)),
    )
