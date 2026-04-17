import os
import mimetypes
import re
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.db import fetch_history, init_db, save_ocr_run
from app.schemas import (
    OCRResponse,
    SpeechPipelineResponse,
    VideoLocalizationResponse,
    VideoSubtitleResponse,
)
from app.services.ocr_service import fetch_text_with_groq, process_with_groq
from app.services.speech_service import process_speech_pipeline
from app.services.video_subtitle_service import process_video_localization, process_video_subtitles

load_dotenv()

app = FastAPI(title="PS04 OCR API", version="1.0.0")
VIDEO_TEMP_DIR = Path(__file__).resolve().parents[1] / "temp"
VIDEO_TEMP_DIR.mkdir(parents=True, exist_ok=True)
SAFE_VIDEO_FILE_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _normalized_mime(content_type: str | None) -> str:
    raw = (content_type or "application/octet-stream").strip().lower()
    return raw.split(";", 1)[0].strip()

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    await init_db()


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/ocr/history")
async def ocr_history(limit: int = 20) -> dict[str, list[dict]]:
    rows = await fetch_history(limit=max(1, min(limit, 200)))
    return {"items": rows}


@app.post("/api/ocr/process", response_model=OCRResponse)
async def process_document(
    file: UploadFile = File(...),
    target_language: str = Form("English"),
    include_back_translation: bool = Form(False),
):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    mime_type = file.content_type or "application/octet-stream"
    allowed = {
        "image/png",
        "image/jpeg",
        "image/webp",
        "application/pdf",
    }
    if mime_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {mime_type}",
        )

    try:
        result = process_with_groq(
            file_name=file.filename or "document",
            mime_type=mime_type,
            file_bytes=file_bytes,
            target_language=target_language,
            include_back_translation=include_back_translation,
        )
        await save_ocr_run(
            filename=result.filename,
            mime_type=result.mime_type,
            target_language=result.target_language,
            block_count=len(result.blocks),
            metadata={
                **result.metadata,
                "source_language": "Auto",
            },
        )
        return result.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Processing failed: {exc}") from exc


@app.post("/api/ocr/fetch-text")
async def fetch_text(file: UploadFile = File(...)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")

    mime_type = file.content_type or "application/octet-stream"
    allowed = {
        "image/png",
        "image/jpeg",
        "image/webp",
        "application/pdf",
    }
    if mime_type not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {mime_type}",
        )

    try:
        return fetch_text_with_groq(
            file_name=file.filename or "document",
            mime_type=mime_type,
            file_bytes=file_bytes,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Text fetch failed: {exc}") from exc


@app.post("/api/speech/process", response_model=SpeechPipelineResponse)
async def process_speech(
    file: UploadFile = File(...),
    target_language: str = Form("English"),
):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded audio file is empty")

    allowed = {
        "audio/webm",
        "audio/wav",
        "audio/x-wav",
        "audio/mpeg",
        "audio/mp4",
        "audio/ogg",
        "video/webm",
    }
    raw_mime_type = file.content_type or "application/octet-stream"
    mime_type = _normalized_mime(raw_mime_type)
    if mime_type not in allowed and not mime_type.startswith("audio/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio type: {raw_mime_type}",
        )

    try:
        result = process_speech_pipeline(
            file_name=file.filename or "speech.webm",
            file_bytes=file_bytes,
            target_language=target_language,
        )
        return result.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Speech pipeline failed: {exc}") from exc


@app.post("/process", response_model=VideoSubtitleResponse)
@app.post("/api/video/process", response_model=VideoSubtitleResponse)
async def process_video_subtitle_file(file: UploadFile = File(...)):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty")

    raw_mime_type = file.content_type or "application/octet-stream"
    mime_type = _normalized_mime(raw_mime_type)
    if not mime_type.startswith("video/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video type: {raw_mime_type}",
        )

    try:
        result = process_video_subtitles(
            file_name=file.filename or "video.mp4",
            file_bytes=file_bytes,
        )
        return result.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video subtitle processing failed: {exc}") from exc


@app.post("/api/video/localize", response_model=VideoLocalizationResponse)
async def localize_video_file(
    file: UploadFile = File(...),
    target_language: str = Form("English"),
):
    file_bytes = await file.read()
    if not file_bytes:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty")

    raw_mime_type = file.content_type or "application/octet-stream"
    mime_type = _normalized_mime(raw_mime_type)
    if not mime_type.startswith("video/"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video type: {raw_mime_type}",
        )

    try:
        result = process_video_localization(
            file_name=file.filename or "video.mp4",
            file_bytes=file_bytes,
            target_language=target_language,
        )
        return result.model_dump()
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video localization failed: {exc}") from exc


@app.get("/api/video/download/{file_name}")
async def download_localized_video(file_name: str):
    if not SAFE_VIDEO_FILE_RE.fullmatch(file_name):
        raise HTTPException(status_code=400, detail="Invalid file name")

    file_path = VIDEO_TEMP_DIR / file_name
    if not file_path.exists() or not file_path.is_file():
        raise HTTPException(status_code=404, detail="Requested video file was not found")

    media_type = mimetypes.guess_type(file_name)[0] or "application/octet-stream"
    return FileResponse(path=file_path, filename=file_name, media_type=media_type)


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=True)
