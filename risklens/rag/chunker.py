"""Policy/SOP document cleaning and dual chunking strategies (fixed overlap & section-aware)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

import pandas as pd

ChunkStrategy = Literal["fixed_overlap", "section_aware"]


@dataclass(frozen=True)
class DocumentChunk:
    """A single indexed policy chunk with access-control and source metadata."""

    chunk_id: str
    doc_id: str
    title: str
    product: str
    department: str
    access_level: str
    version: str
    section: str
    strategy: ChunkStrategy
    text: str
    effective_date: str = ""


def clean_document_text(text: str) -> str:
    """Normalize whitespace and strip non-printable control characters."""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", str(text))
    cleaned = re.sub(r"\r\n?", "\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def chunk_fixed_overlap(
    text: str,
    chunk_size: int = 360,
    overlap: int = 80,
) -> list[tuple[str, str]]:
    """Split cleaned text into fixed-size character windows with overlap."""
    cleaned = clean_document_text(text)
    if len(cleaned) <= chunk_size:
        return [("full", cleaned)]

    chunks: list[tuple[str, str]] = []
    start = 0
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        if end < len(cleaned):
            # Snap to nearest whitespace within last 40 chars to avoid mid-word splits
            ws = cleaned.rfind(" ", max(start + 1, end - 40), end)
            if ws > start:
                end = ws
        slice_txt = cleaned[start:end].strip()
        if slice_txt:
            chunks.append((f"window_{len(chunks)}", slice_txt))
        if end >= len(cleaned):
            break
        start = max(start + 1, end - overlap)
    return chunks


def chunk_section_aware(
    text: str,
    doc_title: str,
    doc_id: str,
    max_chars: int = 750,
    overlap: int = 80,
) -> list[tuple[str, str]]:
    """Split markdown policy documents along ## section headings while preserving header context."""
    cleaned = clean_document_text(text)
    parts = re.split(r"(?=^##\s+)", cleaned, flags=re.MULTILINE)
    sections: list[tuple[str, str]] = []
    header_prefix = f"{doc_id}: {doc_title}"

    for part in parts:
        block = part.strip()
        if not block:
            continue
        first_line = block.splitlines()[0].strip()
        if first_line.startswith("## "):
            sec_name = first_line.lstrip("# ").strip()
            body = f"{header_prefix}\n{block}"
        elif first_line.startswith("# "):
            sec_name = "Header & Metadata"
            body = block
        else:
            sec_name = "General"
            body = f"{header_prefix}\n{block}"

        if len(body) <= max_chars:
            sections.append((sec_name, body))
        else:
            sub_chunks = chunk_fixed_overlap(body, chunk_size=max_chars, overlap=overlap)
            for idx, (_, sub_txt) in enumerate(sub_chunks):
                sections.append((f"{sec_name} (part {idx + 1})", sub_txt))

    return sections or [("General", cleaned)]


def build_chunks(
    policies_df: pd.DataFrame,
    strategy: ChunkStrategy = "section_aware",
) -> list[DocumentChunk]:
    """Convert a policy_documents DataFrame into metadata-tagged chunks."""
    all_chunks: list[DocumentChunk] = []
    for _, row in policies_df.iterrows():
        doc_id = str(row["doc_id"])
        title = str(row["title"])
        content = str(row["content"])

        if strategy == "fixed_overlap":
            raw_parts = chunk_fixed_overlap(content)
            prefix = "fixed"
        elif strategy == "section_aware":
            raw_parts = chunk_section_aware(content, doc_title=title, doc_id=doc_id)
            prefix = "sec"
        else:
            raise ValueError(f"Unsupported chunking strategy: {strategy}")

        for idx, (sec_name, chunk_text) in enumerate(raw_parts):
            all_chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}__{prefix}_{idx}",
                    doc_id=doc_id,
                    title=title,
                    product=str(row["product"]),
                    department=str(row["department"]),
                    access_level=str(row["access_level"]),
                    version=str(row["version"]),
                    section=sec_name,
                    strategy=strategy,
                    text=chunk_text,
                    effective_date=str(row.get("effective_date", "") or ""),
                )
            )
    return all_chunks
