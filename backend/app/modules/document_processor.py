from __future__ import annotations

import csv
import logging
import re
import uuid
from pathlib import Path
from typing import Any

from docx import Document as DocxDocument
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import CharacterTextSplitter, RecursiveCharacterTextSplitter
from pypdf import PdfReader

from backend.app.models.schemas import DocumentChunk, DocumentInfo

logger = logging.getLogger("forgeai.docs")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".csv", ".md"}


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"\r\n|\r", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_text_from_file(file_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Extract text and structured sections from PDF, DOCX, TXT, or CSV."""
    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")

    sections: list[dict[str, Any]] = []

    if ext == ".pdf":
        reader = PdfReader(str(file_path))
        full_parts = []
        for idx, page in enumerate(reader.pages, start=1):
            txt = clean_text(page.extract_text() or "")
            if txt:
                sections.append({"text": txt, "page": idx})
                full_parts.append(f"[Page {idx}]\n{txt}")
        return "\n\n".join(full_parts), sections

    if ext == ".docx":
        doc = DocxDocument(str(file_path))
        paras = [clean_text(p.text) for p in doc.paragraphs if clean_text(p.text)]
        for table in doc.tables:
            for row in table.rows:
                cells = [clean_text(c.text) for c in row.cells]
                if any(cells):
                    paras.append(" | ".join(cells))
        full = "\n\n".join(paras)
        sections.append({"text": full, "page": 1})
        return full, sections

    if ext == ".csv":
        rows_text = []
        with open(file_path, "r", encoding="utf-8-sig", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            headers = reader.fieldnames or []
            for row_idx, row in enumerate(reader, start=1):
                kv = "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None and str(v).strip() != "")
                if kv:
                    row_line = f"Row {row_idx} | {kv}"
                    rows_text.append(row_line)
                    sections.append({"text": row_line, "row": row_idx, "headers": headers})
        full = f"CSV Columns: {', '.join(headers)}\n" + "\n".join(rows_text)
        return full, sections

    # .txt or .md
    raw = file_path.read_text(encoding="utf-8", errors="replace")
    cleaned = clean_text(raw)
    sections.append({"text": cleaned, "page": 1})
    return cleaned, sections


def chunk_text(
    text: str,
    doc_id: str,
    filename: str,
    file_type: str,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    strategy: str = "recursive_sentence",
    sections: list[dict[str, Any]] | None = None,
) -> list[DocumentChunk]:
    """Split document text into overlapping chunks preserving source metadata."""
    if not text.strip():
        return []

    chunk_size = max(150, chunk_size)
    chunk_overlap = max(0, min(chunk_overlap, chunk_size // 2))

    # For CSV, group rows into manageable chunks so each row remains intact
    if file_type == ".csv" and sections:
        chunks: list[DocumentChunk] = []
        buf: list[str] = []
        buf_len = 0
        idx = 0
        for sec in sections:
            line = sec["text"]
            if buf and buf_len + len(line) + 1 > chunk_size:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc_id}_c{idx}",
                        doc_id=doc_id,
                        filename=filename,
                        file_type=file_type,
                        chunk_index=idx,
                        text="\n".join(buf),
                        metadata={"source": filename, "file_type": file_type, "chunk_index": idx},
                    )
                )
                idx += 1
                buf = buf[-1:] if chunk_overlap > 0 else []
                buf_len = sum(len(x) for x in buf)
            buf.append(line)
            buf_len += len(line) + 1
        if buf:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc_id}_c{idx}",
                    doc_id=doc_id,
                    filename=filename,
                    file_type=file_type,
                    chunk_index=idx,
                    text="\n".join(buf),
                    metadata={"source": filename, "file_type": file_type, "chunk_index": idx},
                )
            )
        return chunks

    if strategy == "fixed_char":
        splitter = CharacterTextSplitter(
            separator="",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    else:
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
        )

    lc_docs = splitter.create_documents(
        texts=[text],
        metadatas=[{"source": filename, "file_type": file_type}],
    )

    return [
        DocumentChunk(
            chunk_id=f"{doc_id}_c{idx}",
            doc_id=doc_id,
            filename=filename,
            file_type=file_type,
            chunk_index=idx,
            text=d.page_content.strip(),
            metadata={**d.metadata, "chunk_index": idx},
        )
        for idx, d in enumerate(lc_docs)
        if d.page_content.strip()
    ]


def process_document(
    file_path: Path,
    doc_id: str | None = None,
    chunk_size: int = 600,
    chunk_overlap: int = 100,
    strategy: str = "recursive_sentence",
) -> tuple[DocumentInfo, str, list[DocumentChunk]]:
    doc_id = doc_id or f"doc_{uuid.uuid4().hex[:10]}"
    ext = file_path.suffix.lower()
    text, sections = extract_text_from_file(file_path)
    chunks = chunk_text(
        text=text,
        doc_id=doc_id,
        filename=file_path.name,
        file_type=ext,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        strategy=strategy,
        sections=sections,
    )
    summary = text[:350].replace("\n", " ").strip()
    if len(text) > 350:
        summary += "..."
    info = DocumentInfo(
        doc_id=doc_id,
        filename=file_path.name,
        file_type=ext.lstrip("."),
        size_bytes=file_path.stat().st_size,
        char_count=len(text),
        chunk_count=len(chunks),
        summary=summary,
        path=str(file_path),
    )
    return info, text, chunks
