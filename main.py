import logging
import os
import re
from pathlib import Path
from typing import TypedDict

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
import uvicorn


app = FastAPI(title="document-extractor")
logger = logging.getLogger(__name__)

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)


class TextBlock(TypedDict):
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    chars: int
    cx: float


class ColumnSpec(TypedDict):
    left: float
    right: float
    chars: int


class DocumentElement(BaseModel):
    type: str
    content: str
    page: int
    indexable: bool = True


class ExtractResponse(BaseModel):
    elements: list[DocumentElement]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
async def extract_document(
    file: UploadFile | None = File(None),
    file_kind: str = Form(...),
    original_name: str = Form(""),
    content_type: str = Form(""),
) -> ExtractResponse:
    resolved_kind = file_kind.strip().lower()

    if resolved_kind != "pdf":
        raise HTTPException(status_code=400, detail=f"unsupported file_kind: {resolved_kind}")
    if file is None:
        raise HTTPException(status_code=400, detail="pdf file is required")

    payload = await file.read()
    resolved_name = original_name.strip() or file.filename or "unknown.pdf"
    resolved_content_type = content_type.strip() or "application/pdf"

    return ExtractResponse(
        elements=extract_pdf_elements(
            payload,
            filename=resolved_name,
            content_type=resolved_content_type,
        )
    )

def extract_pdf_elements(payload: bytes, filename: str, content_type: str) -> list[DocumentElement]:
    elements: list[DocumentElement] = []
    with pymupdf.open(stream=payload, filetype="pdf") as doc:
        page_count = len(doc)
        title = extract_document_title(doc, filename)
        metadata_text = (
            f"Actual uploaded filename: {filename}\n"
            f"Detected file type: PDF\n"
            f"Content-Type: {content_type}\n"
            f"Document title: {title}\n"
            f"Total pages: {page_count}"
        )
        elements.append(DocumentElement(type="heading", content="Document Metadata", page=1))
        elements.append(DocumentElement(type="paragraph", content=metadata_text, page=1))

        for page_index, page in enumerate(doc, start=1):
            raw_text = extract_page_text(page, page_index)
            normalized = normalize_text(raw_text)
            if not normalized:
                elements.append(
                    DocumentElement(
                        type="paragraph",
                        content=f"Page {page_index} has no extractable text. OCR fallback can be added here later.",
                        page=page_index,
                        indexable=False,
                    )
                )
                continue

            if page_index == 1:
                elements.append(
                    DocumentElement(
                        type="paragraph",
                        content=f"Page 1 overview: {build_page_overview(normalized)}",
                        page=1,
                    )
                )

            blocks = [block.strip() for block in normalized.split("\n\n") if block.strip()]
            for block in blocks:
                lines = [line.strip() for line in block.split("\n") if line.strip()]
                if not lines:
                    continue

                first_line = lines[0]
                if is_heading(first_line):
                    elements.append(DocumentElement(type="heading", content=first_line, page=page_index))
                    remaining = normalize_text("\n".join(lines[1:]))
                    if remaining:
                        elements.append(DocumentElement(type="paragraph", content=remaining, page=page_index))
                    continue

                elements.append(
                    DocumentElement(
                        type="paragraph",
                        content=normalize_text(block),
                        page=page_index,
                    )
                )

    return elements


def extract_page_text(page: pymupdf.Page, page_index: int) -> str:
    horizontal_text = page.get_text("text") or ""
    blocks = get_page_text_blocks(page)
    if len(blocks) < 6:
        return horizontal_text

    columns = detect_vertical_columns(blocks, page.rect.width)
    if not columns:
        logger.debug("page=%d layout=horizontal reason=uncertain", page_index)
        return horizontal_text

    vertical_text = build_vertical_column_text(blocks, columns)
    if not vertical_text:
        logger.debug("page=%d layout=horizontal reason=empty_vertical_output", page_index)
        return horizontal_text

    logger.info("page=%d layout=vertical columns=%d", page_index, len(columns))
    return vertical_text


def get_page_text_blocks(page: pymupdf.Page) -> list[TextBlock]:
    out: list[TextBlock] = []
    for block in page.get_text("blocks"):
        if len(block) < 6:
            continue
        x0, y0, x1, y1, text, _, block_type = block
        if int(block_type) != 0:
            continue
        clean = normalize_text(text or "")
        if not clean:
            continue
        out.append(
            {
                "x0": float(x0),
                "y0": float(y0),
                "x1": float(x1),
                "y1": float(y1),
                "text": clean,
                "chars": len(clean),
                "cx": (float(x0) + float(x1)) / 2.0,
            }
        )
    return out


def detect_vertical_columns(blocks: list[TextBlock], page_width: float) -> list[ColumnSpec]:
    if page_width <= 0 or len(blocks) < 6:
        return []

    sorted_by_center = sorted(blocks, key=lambda item: item["cx"])
    total_chars = sum(item["chars"] for item in sorted_by_center)
    if total_chars < 240:
        return []

    min_gap = max(36.0, page_width * 0.14)
    boundaries: list[float] = []
    for idx in range(len(sorted_by_center) - 1):
        left_center = sorted_by_center[idx]["cx"]
        right_center = sorted_by_center[idx + 1]["cx"]
        gap = right_center - left_center
        if gap >= min_gap:
            boundaries.append((left_center + right_center) / 2.0)

    if not boundaries:
        return []

    segments: list[list[TextBlock]] = [[] for _ in range(len(boundaries) + 1)]
    for block in sorted_by_center:
        segment_idx = 0
        while segment_idx < len(boundaries) and block["cx"] >= boundaries[segment_idx]:
            segment_idx += 1
        segments[segment_idx].append(block)

    columns: list[ColumnSpec] = []
    for seg in segments:
        if not seg:
            continue
        chars = sum(item["chars"] for item in seg)
        if chars < max(120, int(total_chars * 0.12)):
            continue
        left = min(item["x0"] for item in seg)
        right = max(item["x1"] for item in seg)
        columns.append({"left": left, "right": right, "chars": chars})

    if len(columns) < 2:
        return []

    columns.sort(key=lambda item: item["left"])
    major_chars = sum(item["chars"] for item in columns)
    if major_chars < int(total_chars * 0.55):
        return []

    for idx in range(len(columns) - 1):
        gap = columns[idx + 1]["left"] - columns[idx]["right"]
        if gap < page_width * 0.06:
            return []

    if len(columns) > 3:
        columns = sorted(columns, key=lambda item: item["chars"], reverse=True)[:3]
        columns.sort(key=lambda item: item["left"])

    return columns


def build_vertical_column_text(blocks: list[TextBlock], columns: list[ColumnSpec]) -> str:
    sections: list[str] = []
    for index, column in enumerate(columns, start=1):
        col_blocks = [
            block
            for block in blocks
            if (block["cx"] >= column["left"] and block["cx"] <= column["right"])
        ]
        if not col_blocks:
            continue
        col_blocks.sort(key=lambda item: (item["y0"], item["x0"]))
        col_text = normalize_text("\n".join(item["text"] for item in col_blocks))
        if not col_text:
            continue
        sections.append(f"Column {index}:\n{col_text}")

    return "\n\n".join(sections).strip()


def extract_document_title(doc: pymupdf.Document, filename: str) -> str:
    metadata = doc.metadata or {}
    metadata_title = (metadata.get("title") or "").strip()
    if metadata_title:
        return metadata_title

    if len(doc) > 0:
        first_page_text = normalize_text(doc[0].get_text("text") or "")
        first_line = first_page_text.split("\n", 1)[0].strip() if first_page_text else ""
        if first_line:
            return first_line[:160]

    return filename


def build_page_overview(text: str) -> str:
    compact = " ".join(text.split())
    return compact[:280] + ("..." if len(compact) > 280 else "")


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def is_heading(line: str) -> bool:
    compact = " ".join(line.split())
    if not compact:
        return False
    if len(compact) <= 90 and compact.isupper():
        return True
    if len(compact) <= 70 and compact.endswith(":"):
        return True
    if len(compact.split()) <= 6:
        return True
    return False

def get_bind_host() -> str:
    host = os.getenv("EXTRACTOR_HOST", "").strip()
    if not host:
        raise RuntimeError("EXTRACTOR_HOST is required")
    return host


def get_bind_port() -> int:
    raw_port = os.getenv("EXTRACTOR_PORT", "").strip()
    if not raw_port:
        raise RuntimeError("EXTRACTOR_PORT is required")
    try:
        return int(raw_port)
    except ValueError:
        raise RuntimeError("EXTRACTOR_PORT must be a valid integer") from None


if __name__ == "__main__":
    uvicorn.run("main:app", host=get_bind_host(), port=get_bind_port(), reload=False)
