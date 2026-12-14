"""Multi-format document parsers (.pdf, .txt, .md, .docx) with content hashing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from genrag.core.exceptions import IngestionError
from genrag.core.logging import get_logger

logger = get_logger(__name__)

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".markdown", ".docx"}


@dataclass
class ParsedPage:
    page: Optional[int]
    text: str
    section_hint: Optional[str] = None


@dataclass
class ParsedDocument:
    source: str
    doc_type: str
    pages: List[ParsedPage] = field(default_factory=list)
    content_hash: str = ""

    @property
    def full_text(self) -> str:
        return "\n\n".join(p.text for p in self.pages if p.text.strip())


def _extract_heading_hint(text: str) -> Optional[str]:
    for line in text.splitlines()[:10]:
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip()[:120]
        if 4 <= len(s) <= 90 and (s.isupper() or re.match(r"^(Chapter|Section|\d+\.)\s+", s, re.I)):
            return s
    return None


def _parse_pdf(path: Path, llama_cloud_api_key: Optional[str] = None) -> List[ParsedPage]:
    pages: List[ParsedPage] = []

    if llama_cloud_api_key:
        try:
            from llama_parse import LlamaParse

            logger.info(f"Parsing '{path.name}' with LlamaParse.")
            parser = LlamaParse(
                api_key=llama_cloud_api_key,
                result_type="markdown",
                premium_mode=True,
                verbose=False,
            )
            docs = parser.load_data(str(path))
            for i, d in enumerate(docs, start=1):
                if d.text and d.text.strip():
                    pages.append(
                        ParsedPage(page=i, text=d.text.strip(), section_hint=_extract_heading_hint(d.text))
                    )
            if pages:
                return pages
        except Exception as exc:
            logger.warning(f"LlamaParse failed for '{path.name}' ({exc}); falling back to PyMuPDF.")

    # PyMuPDF (fitz) preserves reading order & layout well locally
    try:
        import fitz

        with fitz.open(str(path)) as doc:
            for idx, page in enumerate(doc, start=1):
                txt = page.get_text("text").strip()
                if txt:
                    pages.append(
                        ParsedPage(page=idx, text=txt, section_hint=_extract_heading_hint(txt))
                    )
        if pages:
            return pages
    except Exception as exc:
        logger.warning(f"PyMuPDF failed for '{path.name}' ({exc}); falling back to pypdf.")

    try:
        try:
            import pypdf
        except ImportError:
            import PyPDF2 as pypdf

        with open(path, "rb") as f:
            reader = pypdf.PdfReader(f)
            for idx, page in enumerate(reader.pages, start=1):
                txt = (page.extract_text() or "").strip()
                if txt:
                    pages.append(
                        ParsedPage(page=idx, text=txt, section_hint=_extract_heading_hint(txt))
                    )
    except Exception as exc:
        raise IngestionError(f"Unable to parse PDF '{path.name}': {exc}") from exc

    return pages


def _parse_docx(path: Path) -> List[ParsedPage]:
    try:
        import docx

        document = docx.Document(str(path))
        blocks: List[str] = []
        for para in document.paragraphs:
            txt = para.text.strip()
            if not txt:
                continue
            style_name = (para.style.name or "").lower() if para.style else ""
            if "heading 1" in style_name:
                blocks.append(f"# {txt}")
            elif "heading 2" in style_name:
                blocks.append(f"## {txt}")
            elif "heading" in style_name:
                blocks.append(f"### {txt}")
            else:
                blocks.append(txt)

        for table in document.tables:
            for row in table.rows:
                cells = [c.text.strip().replace("\n", " ") for c in row.cells]
                if any(cells):
                    blocks.append(" | ".join(cells))

        joined = "\n\n".join(blocks).strip()
        return [ParsedPage(page=None, text=joined, section_hint=_extract_heading_hint(joined))] if joined else []
    except Exception as exc:
        raise IngestionError(f"Unable to parse DOCX '{path.name}': {exc}") from exc


def parse_file(path: Path, llama_cloud_api_key: Optional[str] = None) -> ParsedDocument:
    """Parses a supported document file and computes its deterministic SHA-256 content hash."""
    if not path.exists():
        raise IngestionError(f"File does not exist: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise IngestionError(f"Unsupported file type '{ext}' for '{path.name}'.")

    raw_bytes = path.read_bytes()
    content_hash = hashlib.sha256(raw_bytes).hexdigest()

    if ext in (".txt", ".md", ".markdown"):
        text = raw_bytes.decode("utf-8", errors="ignore").strip()
        pages = (
            [ParsedPage(page=None, text=text, section_hint=_extract_heading_hint(text))]
            if text
            else []
        )
        doc_type = "md" if ext in (".md", ".markdown") else "txt"
    elif ext == ".pdf":
        pages = _parse_pdf(path, llama_cloud_api_key=llama_cloud_api_key)
        doc_type = "pdf"
    elif ext == ".docx":
        pages = _parse_docx(path)
        doc_type = "docx"
    else:
        pages = []
        doc_type = ext.lstrip(".")

    if not pages:
        raise IngestionError(f"No extractable text found in '{path.name}'.")

    return ParsedDocument(
        source=path.name,
        doc_type=doc_type,
        pages=pages,
        content_hash=content_hash,
    )
