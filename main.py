from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
import pymupdf
import re


app = FastAPI(title="document-extractor")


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
    file: UploadFile = File(...),
    file_kind: str = Form(...),
    original_name: str = Form(""),
    content_type: str = Form(""),
) -> ExtractResponse:
    payload = await file.read()
    resolved_name = original_name.strip() or file.filename or "unknown.pdf"
    resolved_content_type = content_type.strip() or "application/pdf"

    if file_kind != "pdf":
        raise HTTPException(status_code=400, detail=f"unsupported file_kind: {file_kind}")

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
            raw_text = page.get_text("text") or ""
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
