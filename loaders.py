"""Document loaders and chunkers for PDF, Word (.docx), Excel (.xlsx), and CSV."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import List

from config import CHUNK_OVERLAP, CHUNK_SIZE, ROWS_PER_CHUNK, SUPPORTED_EXTENSIONS


@dataclass
class DocumentChunk:
    text: str
    source: str     # filename
    location: str   # e.g. "Page 3", "Paragraphs", "Sheet 'Q1' (rows 2-16)"


def chunk_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> List[str]:
    """Split prose text into overlapping chunks, preferring paragraph/sentence boundaries."""
    cleaned = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: List[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Try to break cleanly at paragraph, newline, sentence, or space
            split_at = -1
            for sep in ("\n\n", "\n", ". ", " "):
                idx = cleaned.rfind(sep, start + chunk_size // 2, end)
                if idx != -1:
                    split_at = idx + len(sep)
                    break
            if split_at != -1:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def load_pdf(path: Path) -> List[DocumentChunk]:
    """Extract text page-by-page from a PDF file."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    chunks: List[DocumentChunk] = []

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        for piece in chunk_text(page_text):
            chunks.append(
                DocumentChunk(
                    text=piece,
                    source=path.name,
                    location=f"Page {page_num}",
                )
            )
    return chunks


def load_docx(path: Path) -> List[DocumentChunk]:
    """Extract paragraphs and tables from a Word (.docx) document."""
    from docx import Document

    doc = Document(str(path))
    sections: List[str] = []

    for para in doc.paragraphs:
        text = para.text.strip()
        if text:
            sections.append(text)

    for table_idx, table in enumerate(doc.tables, start=1):
        rows_text: List[str] = []
        headers: List[str] = []
        for r_idx, row in enumerate(table.rows):
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if not any(cells):
                continue
            if r_idx == 0:
                headers = cells
                rows_text.append(" | ".join(cells))
            elif headers and len(headers) == len(cells):
                pairs = [f"{h}: {v}" for h, v in zip(headers, cells) if v]
                rows_text.append(" | ".join(pairs))
            else:
                rows_text.append(" | ".join(cells))
        if rows_text:
            sections.append(f"[Table {table_idx}]\n" + "\n".join(rows_text))

    full_text = "\n\n".join(sections)
    return [
        DocumentChunk(text=piece, source=path.name, location="Word Document")
        for piece in chunk_text(full_text)
    ]


def _format_table_rows(
    headers: List[str],
    rows: List[List[str]],
    source: str,
    prefix: str,
) -> List[DocumentChunk]:
    """Group spreadsheet/CSV rows into chunks while preserving column headers on every row."""
    formatted_rows: List[tuple[int, str]] = []
    for row_num, values in enumerate(rows, start=2):
        pairs = []
        for idx, val in enumerate(values):
            val_str = str(val).strip() if val is not None else ""
            if not val_str:
                continue
            col_name = headers[idx] if idx < len(headers) and headers[idx] else f"Col{idx + 1}"
            pairs.append(f"{col_name}: {val_str}")
        if pairs:
            formatted_rows.append((row_num, " | ".join(pairs)))

    chunks: List[DocumentChunk] = []
    for i in range(0, len(formatted_rows), ROWS_PER_CHUNK):
        batch = formatted_rows[i : i + ROWS_PER_CHUNK]
        start_row = batch[0][0]
        end_row = batch[-1][0]
        header_line = f"{prefix} (rows {start_row}-{end_row})"
        body = "\n".join(f"Row {r_num}: {line}" for r_num, line in batch)
        chunks.append(
            DocumentChunk(
                text=f"{header_line}\n{body}",
                source=source,
                location=header_line,
            )
        )
    return chunks


def load_excel(path: Path) -> List[DocumentChunk]:
    """Extract all sheets from an Excel (.xlsx/.xlsm) workbook."""
    from openpyxl import load_workbook

    wb = load_workbook(filename=str(path), read_only=True, data_only=True)
    chunks: List[DocumentChunk] = []

    try:
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            all_rows = list(ws.iter_rows(values_only=True))
            if not all_rows:
                continue

            # Find first non-empty row as header
            header_idx = None
            for idx, row in enumerate(all_rows):
                if any(cell is not None and str(cell).strip() for cell in row):
                    header_idx = idx
                    break
            if header_idx is None:
                continue

            headers = [
                str(c).strip() if c is not None and str(c).strip() else f"Col{i + 1}"
                for i, c in enumerate(all_rows[header_idx])
            ]
            data_rows = [list(r) for r in all_rows[header_idx + 1 :]]
            chunks.extend(
                _format_table_rows(
                    headers=headers,
                    rows=data_rows,
                    source=path.name,
                    prefix=f"Sheet '{sheet_name}'",
                )
            )
    finally:
        wb.close()

    return chunks


def load_csv(path: Path) -> List[DocumentChunk]:
    """Extract rows from a CSV file with UTF-8 / Latin-1 fallback."""
    raw_rows: List[List[str]] = []
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with path.open("r", encoding=encoding, newline="") as f:
                raw_rows = list(csv.reader(f))
            break
        except UnicodeDecodeError:
            continue

    if not raw_rows:
        return []

    headers = [h.strip() or f"Col{i + 1}" for i, h in enumerate(raw_rows[0])]
    data_rows = raw_rows[1:]
    return _format_table_rows(
        headers=headers,
        rows=data_rows,
        source=path.name,
        prefix="CSV",
    )


def load_document(path: Path) -> List[DocumentChunk]:
    """Dispatch document loading based on file extension."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}' for {path.name}. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        return load_pdf(path)
    if ext == ".docx":
        return load_docx(path)
    if ext in {".xlsx", ".xlsm"}:
        return load_excel(path)
    if ext == ".csv":
        return load_csv(path)
    return []
