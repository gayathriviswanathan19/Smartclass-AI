"""Metadata-aware recursive and semantic-boundary text chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.ingestion import ExtractedDocument


@dataclass
class TextChunk:
    chunk_id: str
    chunk_index: int
    document_id: int
    doc_name: str
    category: str
    page_number: int
    section_title: str
    text: str
    char_count: int
    token_estimate: int


def _infer_section_title(text: str, fallback: str = "General") -> str:
    """Extract likely heading/section title from the first line of a chunk."""
    for line in text.splitlines():
        candidate = line.strip().lstrip("#").strip()
        if 3 <= len(candidate) <= 90 and not candidate.endswith("."):
            if candidate.isupper() or re.match(r"^(\d+[\.\)]|[A-Z][a-z]+)", candidate):
                return candidate
    return fallback


def chunk_extracted_document(
    extracted: ExtractedDocument,
    *,
    document_id: int,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split extracted document pages into overlapping, metadata-enriched chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=max(200, chunk_size),
        chunk_overlap=max(0, min(chunk_overlap, chunk_size // 2)),
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", " ", ""],
        length_function=len,
    )

    chunks: list[TextChunk] = []
    chunk_idx = 0
    current_section = "Overview"

    for page in extracted.pages:
        page_splits = splitter.split_text(page.text)
        for piece in page_splits:
            cleaned_piece = piece.strip()
            if not cleaned_piece:
                continue
            section = _infer_section_title(cleaned_piece, fallback=current_section)
            current_section = section
            token_est = max(1, len(cleaned_piece.split()))
            chunk_id = f"doc_{document_id}_p{page.page_number}_c{chunk_idx}"
            chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    chunk_index=chunk_idx,
                    document_id=document_id,
                    doc_name=extracted.original_filename,
                    category=extracted.category,
                    page_number=page.page_number,
                    section_title=section,
                    text=cleaned_piece,
                    char_count=len(cleaned_piece),
                    token_estimate=token_est,
                )
            )
            chunk_idx += 1

    return chunks
