import glob
import logging
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import pymupdf
from fastapi import FastAPI, File, Form, HTTPException, Response, UploadFile
from pydantic import BaseModel
from yt_dlp import YoutubeDL


app = FastAPI(title="document-extractor")
logger = logging.getLogger(__name__)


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
    attempt_errors: list[str] = []
    duration_checked = False

    for attempt_name, options in iter_ytdlp_attempts(output_template):
        try:
            logger.info("youtube download attempt=%s url=%s", attempt_name, url)
            with YoutubeDL(options) as downloader:
                info = downloader.extract_info(url, download=False)
                if not duration_checked:
                    validate_youtube_duration(info, duration_limit)
                    duration_checked = True
                downloader.download([url])
            return
        except HTTPException:
            raise
        except Exception as exc:
            message = str(exc).strip() or exc.__class__.__name__
            attempt_errors.append(f"{attempt_name}: {message}")
            logger.warning("youtube download attempt failed attempt=%s url=%s error=%s", attempt_name, url, message)

    raise YoutubeDownloadAttemptError(attempt_errors)


def iter_ytdlp_attempts(output_template: str) -> list[tuple[str, dict[str, Any]]]:
    attempts: list[tuple[str, dict[str, Any]]] = []
    player_client_variants: list[tuple[str, list[str] | None]] = [
        ("default", None),
        ("android", ["android"]),
        ("ios", ["ios"]),
        ("mweb", ["mweb"]),
    ]

    for cookie_name, cookie_options in resolve_ytdlp_cookie_variants():
        for player_name, player_clients in player_client_variants:
            attempt_name = f"{player_name}+{cookie_name}" if cookie_name != "none" else player_name
            attempts.append(
                (
                    attempt_name,
                    build_ytdlp_options(
                        output_template,
                        cookie_options=cookie_options,
                        player_clients=player_clients,
                    ),
                )
            )

    return attempts


def build_ytdlp_options(
    output_template: str,
    *,
    cookie_options: dict[str, Any],
    player_clients: list[str] | None = None,
) -> dict[str, Any]:
    options: dict[str, Any] = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "outtmpl": output_template,
        "extractor_retries": 2,
        "fragment_retries": 2,
        "skip_unavailable_fragments": True,
        "http_headers": {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"
        },
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    if player_clients:
        options["extractor_args"] = {
            "youtube": {
                "player_client": player_clients,
            }
        }

    options.update(cookie_options)
    return options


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
        return int(os.getenv("YOUTUBE_MAX_DURATION_SECONDS", "1800"))
    except ValueError:
        return 1800


def resolve_ytdlp_cookie_variants() -> list[tuple[str, dict[str, Any]]]:
    variants: list[tuple[str, dict[str, Any]]] = []

    env_cookie_file = (os.getenv("YTDLP_COOKIE_FILE") or "").strip()
    if env_cookie_file:
        if is_netscape_cookie_file(env_cookie_file):
            variants.append(("cookie-file", {"cookiefile": env_cookie_file}))
        return variants or [("none", {})]

    default_cookie_file = os.path.join(os.path.dirname(__file__), "cookies.txt")
    if is_netscape_cookie_file(default_cookie_file):
        variants.append(("cookie-file", {"cookiefile": default_cookie_file}))
        return variants

    browsers = resolve_cookie_browser_candidates()
    for browser in browsers:
        variants.append((f"browser-{browser}", {"cookiesfrombrowser": (browser,)}))

    variants.append(("none", {}))
    return dedupe_cookie_variants(variants)


def resolve_cookie_browser_candidates() -> list[str]:
    configured = (os.getenv("YTDLP_COOKIES_FROM_BROWSER") or "").strip().lower()
    candidates: list[str] = []

    if configured:
        candidates.append(configured)

    for browser in detect_available_cookie_browsers():
        candidates.append(browser)

    if not candidates:
        candidates.extend(["chrome", "edge", "brave"])

    return dedupe_strings(candidates)


def detect_available_cookie_browsers() -> list[str]:
    browser_paths = {
        "chrome": [
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ],
        "edge": [
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        ],
        "brave": [
            r"C:\Program Files\BraveSoftware\Brave-Browser\Application\brave.exe",
            r"C:\Program Files (x86)\BraveSoftware\Brave-Browser\Application\brave.exe",
        ],
        "firefox": [
            r"C:\Program Files\Mozilla Firefox\firefox.exe",
            r"C:\Program Files (x86)\Mozilla Firefox\firefox.exe",
        ],
    }

    detected: list[str] = []
    for browser, paths in browser_paths.items():
        if any(os.path.exists(path) for path in paths):
            detected.append(browser)

    return detected


def dedupe_cookie_variants(variants: list[tuple[str, dict[str, Any]]]) -> list[tuple[str, dict[str, Any]]]:
    deduped: list[tuple[str, dict[str, Any]]] = []
    seen: set[str] = set()

    for name, options in variants:
        key = f"{name}:{repr(sorted(options.items()))}"
        if key in seen:
            continue
        seen.add(key)
        deduped.append((name, options))

    return deduped


def dedupe_strings(values: list[str]) -> list[str]:
    deduped: list[str] = []
    seen: set[str] = set()

    for value in values:
        normalized = value.strip().lower()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        deduped.append(normalized)

    return deduped


def is_netscape_cookie_file(path: str) -> bool:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as handle:
            for raw_line in handle:
                line = raw_line.strip()
                if not line:
                    continue
                return line.startswith("# Netscape HTTP Cookie File")
    except OSError:
        return False

    return False

def normalize_youtube_download_error(exc: Exception) -> str:
    if isinstance(exc, YoutubeDownloadAttemptError):
        message = " | ".join(exc.attempt_errors)
    else:
        message = str(exc).strip()
    compact = " ".join(message.split())
    lower = compact.lower()

    if "sign in to confirm you’re not a bot" in lower or "sign in to confirm you're not a bot" in lower:
        return (
            "youtube download failed due to bot verification. "
            + describe_cookie_configuration()
        )

    if "cookies-from-browser" in lower or "use --cookies" in lower:
        return (
            "youtube download needs browser cookies. "
            + describe_cookie_configuration()
        )

    if "could not copy" in lower and "cookie database" in lower:
        return (
            "youtube download could not read any available browser cookie database. "
            "Close the browser completely and try again, switch YTDLP_COOKIES_FROM_BROWSER to a different browser, "
            "or use YTDLP_COOKIE_FILE with an exported cookies.txt file."
        )

    if "does not look like a netscape format cookies file" in lower:
        return (
            "youtube cookies file is invalid. "
            "Export a Netscape-format cookies.txt file, or remove the cookie-file setting and use "
            "YTDLP_COOKIES_FROM_BROWSER=chrome (or edge/brave/firefox)."
        )

    if isinstance(exc, YoutubeDownloadAttemptError):
        return f"youtube download failed after multiple yt-dlp strategies: {compact}"

    return f"youtube download failed: {compact}"


def describe_cookie_configuration() -> str:
    return (
        "Set YTDLP_COOKIES_FROM_BROWSER=chrome (or edge/brave/firefox), "
        "or set YTDLP_COOKIE_FILE to an exported cookies.txt file."
    )
