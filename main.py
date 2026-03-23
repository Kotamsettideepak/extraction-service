import glob
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pymupdf
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel
import uvicorn
from yt_dlp import YoutubeDL


app = FastAPI(title="document-extractor")
logger = logging.getLogger(__name__)

load_dotenv(dotenv_path=Path(__file__).with_name(".env"), override=False)


class YoutubeDownloadAttemptError(Exception):
    def __init__(self, attempt_errors: list[str]):
        self.attempt_errors = attempt_errors
        super().__init__(" | ".join(attempt_errors))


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


@app.post("/download-youtube-audio")
async def download_youtube_audio_endpoint(
    url: str = Form(...),
) -> Response:
    resolved_url = url.strip()
    if not resolved_url:
        raise HTTPException(status_code=400, detail="youtube url is required")

    download_path = ""
    try:
        download_path = download_youtube_audio(resolved_url)
        payload = Path(download_path).read_bytes()
        filename = Path(download_path).name

        return Response(
            content=payload,
            media_type="audio/mpeg",
            headers={
                "X-Downloaded-Filename": filename,
            },
        )
    finally:
        cleanup_downloaded_audio(download_path)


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


def download_youtube_audio(url: str) -> str:
    if not is_youtube_url(url):
        raise HTTPException(status_code=400, detail="invalid youtube url")

    duration_limit = get_youtube_max_duration_seconds()
    output_dir = tempfile.mkdtemp(prefix="youtube-audio-")
    output_template = os.path.join(output_dir, "%(id)s.%(ext)s")

    try:
        run_youtube_download(url, output_template, duration_limit)
    except HTTPException:
        raise
    except Exception as exc:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail=normalize_youtube_download_error(exc)) from exc

    downloaded_files = glob.glob(os.path.join(output_dir, "*.mp3"))
    if not downloaded_files:
        shutil.rmtree(output_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="youtube audio download did not produce an mp3 file")

    return downloaded_files[0]


def run_youtube_download(url: str, output_template: str, duration_limit: int) -> None:
    ydl_opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": output_template,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    logger.info("youtube download url=%s", url)
    try:
        with YoutubeDL(ydl_opts) as downloader:
            info = downloader.extract_info(url, download=False)
            validate_youtube_duration(info, duration_limit)
            downloader.download([url])
    except HTTPException:
        raise
    except Exception as exc:
        message = str(exc).strip() or exc.__class__.__name__
        logger.warning("youtube download failed url=%s error=%s", url, message)
        raise YoutubeDownloadAttemptError([message]) from exc


def validate_youtube_duration(info: dict[str, Any], duration_limit: int) -> None:
    duration = float(info.get("duration") or 0.0)
    if duration_limit > 0 and duration > duration_limit:
        raise HTTPException(
            status_code=400,
            detail=f"youtube video is too long; limit is {duration_limit} seconds",
        )


def cleanup_downloaded_audio(download_path: str) -> None:
    if not download_path:
        return

    try:
        shutil.rmtree(str(Path(download_path).parent), ignore_errors=True)
    except OSError:
        pass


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


def is_youtube_url(value: str) -> bool:
    lower = value.strip().lower()
    return (
        lower.startswith("https://www.youtube.com/")
        or lower.startswith("https://youtube.com/")
        or lower.startswith("https://youtu.be/")
    )


def get_youtube_max_duration_seconds() -> int:
    try:
        return int(os.getenv("YOUTUBE_MAX_DURATION_SECONDS", "3600"))
    except ValueError:
        return 3600


def normalize_youtube_download_error(exc: Exception) -> str:
    if isinstance(exc, YoutubeDownloadAttemptError):
        message = " | ".join(exc.attempt_errors)
    else:
        message = str(exc).strip()
    compact = " ".join(message.split())

    if isinstance(exc, YoutubeDownloadAttemptError):
        return f"youtube download failed: {compact}"

    return f"youtube download failed: {compact}"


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
