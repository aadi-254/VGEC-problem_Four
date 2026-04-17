# PS04 - AI OCR + Translation + Speech Pipeline

CODESTORM Hackathon 2K26 project for multilingual OCR, translation, and speech-to-speech conversion.

## 1. What This Project Does

This system accepts scanned documents and voice input, then runs AI pipelines to produce translated outputs.

Main capabilities:

- OCR for images and PDFs (multi-language blocks with bounding boxes)
- Translation to English or any target language
- Extracted text view plus translated text view
- Live camera text detection (periodic frame OCR)
- Speech pipeline: audio -> text -> English bridge -> target language -> audio
- Video subtitle extraction page (upload video -> transcribe -> save subtitle text file)
- Export OCR output as JSON and PDF
- Store OCR run history in SQLite

## 2. Tech Stack

- Frontend: React + Vite
- Backend API: FastAPI
- OCR + translation model: Groq (`meta-llama/llama-4-scout-17b-16e-instruct`)
- Translation fallback service: Lingva instances
- Speech-to-text: faster-whisper (with optional Groq Whisper fallback)
- Text-to-speech: Kokoro ONNX (`kokoro-v0_19.onnx` + `voices.bin`)
- Database: SQLite via `aiosqlite`
- PDF rendering: `pypdfium2` + `pillow`

## 3. High-Level Architecture

```text
Frontend (React)
	|
	| HTTP (multipart/form-data + JSON)
	v
Backend (FastAPI)
	|- /api/ocr/process      -> OCR + translation pipeline
	|- /api/ocr/fetch-text   -> OCR text-only pipeline
	|- /api/speech/process   -> speech-to-speech pipeline
	|- /process              -> video subtitle extraction (compat endpoint)
	|- /api/video/process    -> video subtitle extraction
	|- /api/ocr/history      -> SQLite history
	v
External AI/Services
	|- Groq chat model (OCR parsing + text translation)
	|- Lingva (EN -> target translation when target code is known)
	|- faster-whisper (local STT)
	|- Groq Whisper fallback STT
	|- Kokoro ONNX (local TTS)
```

## 4. End-to-End Pipelines

### 4.1 OCR + Translation Pipeline (`POST /api/ocr/process`)

1. Frontend uploads image/PDF and target language.
2. Backend validates MIME (`image/png`, `image/jpeg`, `image/webp`, `application/pdf`).
3. For PDFs, backend renders up to first 5 pages into PNG.
4. Each image/page is sent to Groq with a strict JSON OCR prompt.
5. Backend normalizes block output (`id`, `language`, `confidence`, `original_text`, `translated_text`, `bbox`).
6. Translation routing:
	 - If target is English: keep OCR English translation.
	 - If target has a known code: try Lingva (`en -> target`) chunked translation.
	 - If Lingva fails (or target is custom/unknown): use Groq text translation fallback.
7. Backend aggregates:
	 - `extracted_text` (combined original text)
	 - `translated_text` (combined translated text)
	 - `blocks[]` + metadata
8. OCR run metadata is saved into SQLite history.

### 4.2 OCR Text-Only Pipeline (`POST /api/ocr/fetch-text`)

1. Accepts image/PDF.
2. Reuses OCR extraction flow.
3. Returns text-focused response (`text`, `blocks`, `metadata`) for fast detection use cases.

### 4.3 Live Camera Pipeline (Frontend)

1. Browser camera stream starts with `getUserMedia`.
2. Frame is captured to canvas every few seconds.
3. Frame is posted to `/api/ocr/fetch-text`.
4. If no text is detected, frontend retries with a center zoom crop.
5. UI shows:
	 - latest detected text
	 - last frame sent to OCR
	 - rolling detection timeline
	 - optional recorded session video

### 4.4 Speech Pipeline (`POST /api/speech/process`)

1. Frontend records voice (typically webm/opus).
2. Backend normalizes MIME (handles values like `audio/webm;codecs=opus`).
3. STT with faster-whisper across multiple decoding attempts.
4. If local STT is weak and fallback is enabled, backend tries Groq Whisper STT.
5. Transcript is translated to English (bridge step) with Groq.
6. English is translated to target language:
	 - Lingva for known language codes
	 - Groq fallback for failures/custom targets
7. TTS generation with Kokoro ONNX.
8. If Kokoro assets are missing/fail, text output still succeeds and frontend can use browser speech fallback.

### 4.5 Video Subtitle Pipeline (`POST /process` or `POST /api/video/process`)

1. Frontend video page uploads a video file as multipart form data.
2. Backend validates the upload as video MIME.
3. faster-whisper (`base` by default) transcribes the video file with timestamped segments.
4. Subtitle lines are serialized into text format:
	- `[start_s -> end_s] subtitle text`
5. Backend saves file under `backend/temp/subtitles_<original_filename>.txt`.
6. API response includes subtitle text, segment list, and saved file path.

### 4.6 Video Localization Pipeline (`POST /api/video/localize`)

1. Frontend uploads video and selected target language.
2. Backend transcribes timestamped source segments with faster-whisper.
3. Source subtitle text file is written to `backend/temp/`.
4. Segment text is translated to the target language using Groq translation.
5. A translated subtitle text file is written to `backend/temp/`.
6. MoviePy overlays translated text clips on the video timeline.
7. Original audio is removed from the output video (`audio=False`).
8. Localized video is saved in `backend/temp/` and exposed via download endpoint.

## 5. API Overview

### `GET /api/health`

- Returns `{ "status": "ok" }`

### `GET /api/ocr/history?limit=20`

- Returns latest OCR runs from SQLite.

### `POST /api/ocr/process`

- Form fields:
	- `file` (image or PDF)
	- `target_language` (for example: `English`, `French`, `pt`, `pt-BR`, `Turkish`)
	- `include_back_translation` (`true` or `false`)
- Returns `OCRResponse` with `blocks`, `extracted_text`, `translated_text`, and metadata.

### `POST /api/ocr/fetch-text`

- Form fields:
	- `file` (image or PDF)
- Returns text-first OCR payload for live camera/debug flows.

### `POST /api/speech/process`

- Form fields:
	- `file` (audio)
	- `target_language`
- Returns `SpeechPipelineResponse` with:
	- `source_text`
	- `english_text`
	- `translated_text`
	- `audio_base64` + `audio_mime_type`
	- metadata (`stt_provider`, `translation_provider`, `tts_available`, etc.)

### `POST /process` and `POST /api/video/process`

- Form fields:
	- `file` (video upload)
- Returns `VideoSubtitleResponse` with:
	- `subtitle_file` (saved txt file path)
	- `subtitle_text`
	- `segments[]` with `start`, `end`, `text`

### `POST /api/video/localize`

- Form fields:
	- `file` (video upload)
	- `target_language`
- Returns `VideoLocalizationResponse` with:
	- source and translated subtitle text/files
	- translated segments with timestamps
	- localized muted video file path
	- `download_url`

### `GET /api/video/download/{file_name}`

- Streams generated localized videos from `backend/temp/`.

## 6. Project Structure

```text
vgec/
	backend/
		app/
			main.py
			db.py
			schemas.py
			services/
				ocr_service.py
				speech_service.py
				video_subtitle_service.py
		data/
		temp/
		models/
			README.md
		requirements.txt
		.env.example
	frontend/
		src/
			App.jsx
			App.css
			VideoPage.jsx
			VideoPage.css
		package.json
```

## 7. Local Setup

### 7.1 Backend

```powershell
cd backend
python -m venv ..\.venv
..\.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Update `backend/.env` with your keys and paths.

Place Kokoro assets in `backend/models/`:

- `kokoro-v0_19.onnx`
- `voices.bin`

Start backend:

```powershell
cd backend
..\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 7.2 Frontend

```powershell
cd frontend
npm install
npm run dev
```

Frontend default API URL is `http://127.0.0.1:8000`. You can override it with `VITE_API_BASE_URL`.

Video page URL:

- `http://localhost:5173/video`

## 8. Environment Variables (Backend)

From `backend/.env.example`:

- `GROQ_API_KEY`
- `LINGVA_BASE_URL`
- `LINGVA_FALLBACK_URLS`
- `WHISPER_MODEL_SIZE`
- `WHISPER_DEVICE`
- `WHISPER_COMPUTE_TYPE`
- `VIDEO_WHISPER_MODEL_SIZE`
- `VIDEO_WHISPER_DEVICE`
- `VIDEO_WHISPER_COMPUTE_TYPE`
- `VIDEO_SUBTITLE_FONT`
- `VIDEO_SUBTITLE_FONT_SIZE`
- `ENABLE_GROQ_STT_FALLBACK`
- `GROQ_STT_MODEL`
- `KOKORO_MODEL_PATH`
- `KOKORO_VOICES_PATH`
- `KOKORO_VOICE`
- `KOKORO_SPEED`
- `PORT`
- `DB_PATH`

## 9. Language Handling Notes

- Source language is auto-detected per block/transcript.
- Target language accepts both names and codes (`French`, `fr`, `pt-BR`, etc.).
- English is used as an internal bridge for both OCR and speech pipelines.
- For custom target labels that do not map to a 2-letter code, Groq direct translation is used.

## 10. Common Issues

- `Missing GROQ_API_KEY in environment`:
	Add a valid Groq key in `backend/.env`.
- `Unsupported file type`:
	Use PNG/JPEG/WEBP/PDF for OCR endpoints.
- `No speech detected in uploaded audio`:
	Record a clearer 2 to 5 second clip with louder speech.
- `Kokoro model files not found`:
	Ensure both ONNX model and `voices.bin` exist at configured paths.
- PDF appears partially processed:
	Current OCR pipeline processes first 5 pages per request.

## 11. What Is Stored

SQLite table `ocr_history` stores:

- filename
- mime type
- target language
- block count
- metadata JSON
- creation timestamp

No raw document files are persisted by default in the backend service.
