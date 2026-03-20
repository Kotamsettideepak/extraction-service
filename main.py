from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from pypdf import PdfReader
import io
import re


app = FastAPI(title="document-extractor")


class DocumentElement(BaseModel):
    type: str
    content: str
    page: int


class ExtractResponse(BaseModel):
    elements: list[DocumentElement]


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
async def extract_document(
    file: UploadFile = File(...),
    file_kind: str = Form(...),
) -> ExtractResponse:
    payload = await file.read()

    if file_kind != "pdf":
        raise HTTPException(status_code=400, detail=f"unsupported file_kind: {file_kind}")

    return ExtractResponse(elements=extract_pdf_elements(payload))


def extract_pdf_elements(payload: bytes) -> list[DocumentElement]:
    reader = PdfReader(io.BytesIO(payload))
    elements: list[DocumentElement] = []

    for page_index, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        normalized = normalize_text(raw_text)
        if not normalized:
            continue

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


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return "\n".join(line.strip() for line in text.split("\n")).strip()


def is_heading(line: str) -> bool:
    compact = " ".join(line.split())
    if not compact:
        return False
    if len(compact) <= 90 and compact == compact.upper():
        return True
    if len(compact) <= 70 and compact.endswith(":"):
        return True
    return False
