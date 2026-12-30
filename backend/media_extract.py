"""Document (.pdf, .txt) and Image OCR extraction helpers for VAAKSETU.

Cross-platform OCR:
- On Linux/Render (when `tesseract` binary is installed): uses pytesseract with
  English + Telugu/Tamil/Kannada/Malayalam/Hindi language packs.
- On Windows (when `tesseract` is not installed): falls back to Windows built-in WinRT OCR.
"""

from __future__ import annotations

import base64
import io
import os
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List

from PIL import Image

_OCR_SCRIPT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ocr_winrt.ps1")

_TESS_LANG_MAP = {
    "te": "tel+eng",
    "ta": "tam+eng",
    "kn": "kan+eng",
    "ml": "mal+eng",
    "hi": "hin+eng",
    "en": "eng",
}


def _decode_base64_payload(data_base64: str) -> bytes:
    raw = data_base64.strip()
    if "," in raw and raw.startswith("data:"):
        raw = raw.split(",", 1)[1]
    return base64.b64decode(raw)


def extract_document_text(filename: str, content_base64: str) -> Dict[str, Any]:
    """Extract text from .pdf, .txt, .md, or .log files."""
    t0 = time.perf_counter()
    raw_bytes = _decode_base64_payload(content_base64)
    lower_name = (filename or "document.txt").lower()

    if lower_name.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError(
                "PDF extraction requires 'pypdf'. Run: python -m pip install pypdf"
            ) from exc

        reader = PdfReader(io.BytesIO(raw_bytes))
        total_pages = len(reader.pages)
        max_pages = min(total_pages, 50)
        parts: List[str] = []
        for idx in range(max_pages):
            page_text = (reader.pages[idx].extract_text() or "").strip()
            if page_text:
                parts.append(page_text)
        extracted = "\n\n".join(parts).strip()
        method = "pypdf"
        pages = total_pages
    else:
        try:
            extracted = raw_bytes.decode("utf-8-sig")
        except UnicodeDecodeError:
            extracted = raw_bytes.decode("latin-1", errors="ignore")
        extracted = extracted.strip()
        method = "plain-text"
        pages = 1

    truncated = False
    if len(extracted) > 15000:
        extracted = extracted[:15000].rstrip()
        truncated = True

    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "filename": filename,
        "text": extracted,
        "pages": pages,
        "char_count": len(extracted),
        "truncated": truncated,
        "method": method,
        "latency_ms": latency_ms,
    }


def _run_windows_ocr(image_path: str) -> str:
    """Invoke Windows built-in WinRT OCR engine via PowerShell (zero extra deps on Windows)."""
    if not os.path.exists(_OCR_SCRIPT_PATH):
        raise RuntimeError(f"OCR helper script not found: {_OCR_SCRIPT_PATH}")
    proc = subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            _OCR_SCRIPT_PATH,
            "-ImgPath",
            image_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "Windows OCR returned an error.")
    return (proc.stdout or "").strip()


def _run_tesseract_ocr(img: Image.Image, language_hint: str) -> tuple[str, str]:
    import pytesseract

    hint = (language_hint or "auto").lower().strip()
    tess_lang = _TESS_LANG_MAP.get(hint, "eng")
    try:
        text = pytesseract.image_to_string(img, lang=tess_lang)
        return (text or "").strip(), tess_lang
    except Exception:
        # Fallback to English if a specific traineddata pack is missing
        if tess_lang != "eng":
            text = pytesseract.image_to_string(img, lang="eng")
            return (text or "").strip(), "eng"
        raise


def extract_image_ocr(
    filename: str,
    image_base64: str,
    language_hint: str = "auto",
) -> Dict[str, Any]:
    """Extract text from uploaded screenshots or memes using Tesseract (Linux) or WinRT (Windows)."""
    t0 = time.perf_counter()
    raw_bytes = _decode_base64_payload(image_base64)
    img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")

    # Resize huge images for fast OCR
    max_dim = 1800
    if max(img.size) > max_dim:
        img.thumbnail((max_dim, max_dim))

    if shutil.which("tesseract"):
        extracted, used_lang = _run_tesseract_ocr(img, language_hint)
        method = "tesseract-ocr"
        languages = used_lang.split("+")
    elif os.name == "nt":
        tmp_fd, tmp_path = tempfile.mkstemp(suffix=".png")
        os.close(tmp_fd)
        try:
            img.save(tmp_path, format="PNG")
            extracted = _run_windows_ocr(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass
        method = "windows-ocr"
        languages = ["en-US" if language_hint in ("auto", "en", "") else language_hint]
    else:
        raise RuntimeError(
            "Image OCR requires 'tesseract-ocr' on Linux servers. Rebuild the Docker image to enable OCR."
        )

    lines = [line.strip() for line in extracted.splitlines() if line.strip()]
    clean_text = "\n".join(lines).strip()
    latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    return {
        "filename": filename,
        "text": clean_text,
        "line_count": len(lines),
        "languages": languages,
        "width": int(img.size[0]),
        "height": int(img.size[1]),
        "method": method,
        "latency_ms": latency_ms,
    }
