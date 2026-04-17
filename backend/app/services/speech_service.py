import base64
import html
import io
import json
import os
import re
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from faster_whisper import WhisperModel
from groq import Groq
from kokoro_onnx import Kokoro
import soundfile as sf

from app.schemas import SpeechPipelineResponse

LANGUAGE_NAME_TO_CODE = {
    "english": "en",
    "arabic": "ar",
    "chinese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "hindi": "hi",
    "russian": "ru",
    "gujarati": "gu",
    "french": "fr",
    "spanish": "es",
}

KOKORO_LANG_MAP = {
    "english": "en-us",
    "arabic": "ar",
    "chinese": "zh",
    "japanese": "ja",
    "korean": "ko",
    "hindi": "hi",
    "russian": "ru",
    "gujarati": "hi",
    "french": "fr",
    "spanish": "es",
}

DEFAULT_LINGVA_BASES = [
    "https://lingva.ml",
    "https://lingva.garudalinux.org",
]

EMOJI_PATTERN = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U0001F1E6-\U0001F1FF"
    "\u2600-\u27BF"
    "]+",
    flags=re.UNICODE,
)

_whisper_model: WhisperModel | None = None
_kokoro_model: Kokoro | None = None


def _has_meaningful_speech(text: str) -> bool:
    candidate = (text or "").strip()
    if not candidate:
        return False
    return re.search(r"[\w\u00C0-\uFFFF]", candidate) is not None


def _lang_to_code(language: str) -> str | None:
    key = language.strip().lower()
    if not key:
        return None
    if key in LANGUAGE_NAME_TO_CODE:
        return LANGUAGE_NAME_TO_CODE[key]
    if len(key) == 2 and key.isalpha():
        return key
    if "-" in key:
        base = key.split("-", 1)[0]
        if len(base) == 2 and base.isalpha():
            return base
    return None


def _is_english_target(language: str) -> bool:
    key = language.strip().lower()
    return key in {"english", "en", "en-us", "en-gb"}


def _decode_html_entities(text: str) -> str:
    return html.unescape(text)


def _split_text_for_lingva(text: str, max_chars: int = 350) -> list[str]:
    stripped = text.strip()
    if not stripped:
        return []

    if len(stripped) <= max_chars:
        return [stripped]

    words = stripped.split()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for word in words:
        word_len = len(word) + (1 if current else 0)
        if current and current_len + word_len > max_chars:
            chunks.append(" ".join(current))
            current = [word]
            current_len = len(word)
        else:
            current.append(word)
            current_len += word_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def _lingva_translate_chunk(text: str, source: str, target: str) -> str:
    if not text.strip():
        return text

    preferred = os.getenv("LINGVA_BASE_URL", "").strip()
    bases = [preferred] if preferred else []

    extra = [
        item.strip() for item in os.getenv("LINGVA_FALLBACK_URLS", "").split(",") if item.strip()
    ]
    bases.extend(extra)
    bases.extend(DEFAULT_LINGVA_BASES)

    seen: set[str] = set()
    ordered_bases: list[str] = []
    for base in bases:
        base = base.rstrip("/")
        if base and base not in seen:
            seen.add(base)
            ordered_bases.append(base)

    encoded = urllib.parse.quote(text, safe="")
    last_error: Exception | None = None

    for base_url in ordered_bases:
        url = f"{base_url}/api/v1/{source}/{target}/{encoded}"
        request = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))

            translated = payload.get("translation") or payload.get("translated") or ""
            if translated:
                return _decode_html_entities(str(translated))
        except Exception as exc:
            last_error = exc
            continue

    if last_error:
        raise ValueError(f"Lingva translation failed: {last_error}") from last_error
    raise ValueError("Lingva translation failed")


def _lingva_translate(text: str, source: str, target: str) -> str:
    chunks = _split_text_for_lingva(text)
    if not chunks:
        return text

    translated_chunks = [_lingva_translate_chunk(chunk, source, target) for chunk in chunks]
    return " ".join(item for item in translated_chunks if item).strip() or text


def _translate_text_with_groq(
    client: Groq,
    text: str,
    target_language: str,
    source_hint: str | None = None,
) -> str:
    if not text.strip():
        return text

    source_prefix = f"Source language hint: {source_hint}. " if source_hint else ""
    prompt = (
        "You are a precise translator. "
        f"{source_prefix}Translate the text into {target_language}. "
        "Return only the translated text and nothing else."
    )

    completion = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0,
        top_p=1,
        max_completion_tokens=1024,
        stream=False,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "text", "text": text},
                ],
            }
        ],
    )
    return (completion.choices[0].message.content or "").strip() or text


def _clean_tts_text(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"https?://\S+", " ", cleaned)
    cleaned = re.sub(r"[*_`#>]+", " ", cleaned)
    cleaned = EMOJI_PATTERN.sub("", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def _guess_audio_suffix(file_name: str) -> str:
    suffix = Path(file_name).suffix.lower()
    if suffix in {".webm", ".wav", ".mp3", ".m4a", ".ogg", ".mp4", ".flac"}:
        return suffix
    return ".webm"


def _get_whisper_model() -> WhisperModel:
    global _whisper_model

    if _whisper_model is not None:
        return _whisper_model

    model_size = os.getenv("WHISPER_MODEL_SIZE", "base")
    device = os.getenv("WHISPER_DEVICE", "cpu")
    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

    try:
        _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        return _whisper_model
    except Exception as exc:
        raise ValueError(f"Failed to initialize faster-whisper model: {exc}") from exc


def _get_kokoro_model() -> Kokoro:
    global _kokoro_model

    if _kokoro_model is not None:
        return _kokoro_model

    backend_root = Path(__file__).resolve().parents[2]
    model_path = Path(
        os.getenv("KOKORO_MODEL_PATH", str(backend_root / "models" / "kokoro-v0_19.onnx"))
    )
    voices_path = Path(os.getenv("KOKORO_VOICES_PATH", str(backend_root / "models" / "voices.bin")))

    if not model_path.exists() or not voices_path.exists():
        raise ValueError(
            "Kokoro model files not found. Set KOKORO_MODEL_PATH and KOKORO_VOICES_PATH in .env."
        )

    try:
        _kokoro_model = Kokoro(str(model_path), str(voices_path))
        return _kokoro_model
    except Exception as exc:
        raise ValueError(f"Failed to initialize Kokoro TTS: {exc}") from exc


def _transcribe_with_groq(client: Groq, file_name: str, file_bytes: bytes) -> str:
    candidate_models = [
        os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
        "whisper-large-v3",
    ]
    tried: set[str] = set()
    last_error: Exception | None = None

    for model in candidate_models:
        model = model.strip()
        if not model or model in tried:
            continue
        tried.add(model)

        try:
            response = client.audio.transcriptions.create(
                file=(file_name, file_bytes),
                model=model,
                response_format="verbose_json",
            )
            text = (getattr(response, "text", "") or "").strip()
            if text:
                return text
        except Exception as exc:
            last_error = exc
            continue

    if last_error:
        raise ValueError(f"Groq STT fallback failed: {last_error}") from last_error
    raise ValueError("Groq STT fallback failed")


def _transcribe_audio_bytes(
    file_name: str,
    file_bytes: bytes,
    client: Groq | None = None,
) -> tuple[str, str]:
    whisper_model = _get_whisper_model()
    suffix = _guess_audio_suffix(file_name)
    temp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(file_bytes)
            temp_path = tmp.name

        attempts = [
            {"beam_size": 5, "vad_filter": True},
            {"beam_size": 5, "vad_filter": False},
            {"beam_size": 1, "vad_filter": False},
        ]

        for options in attempts:
            segments, _ = whisper_model.transcribe(temp_path, **options)
            text = " ".join(segment.text.strip() for segment in segments if segment.text).strip()
            if _has_meaningful_speech(text):
                return text, "faster-whisper"

        enable_groq_stt_fallback = os.getenv("ENABLE_GROQ_STT_FALLBACK", "true").lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        if client is not None and enable_groq_stt_fallback:
            groq_text = _transcribe_with_groq(client, file_name, file_bytes)
            if _has_meaningful_speech(groq_text):
                return groq_text, "groq-whisper-fallback"

        raise ValueError(
            "No speech detected in uploaded audio. Try a clearer recording, louder voice, or 2-5 second clip."
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Speech transcription failed: {exc}") from exc
    finally:
        if temp_path and os.path.exists(temp_path):
            try:
                os.unlink(temp_path)
            except OSError:
                pass


def _synthesize_tts_base64(text: str, target_language: str) -> tuple[str, str, str]:
    kokoro = _get_kokoro_model()

    voice = os.getenv("KOKORO_VOICE", "af_bella")
    try:
        speed = float(os.getenv("KOKORO_SPEED", "1.1"))
    except ValueError:
        speed = 1.1

    requested_lang = KOKORO_LANG_MAP.get(target_language.strip().lower(), "en-us")

    tts_text = _clean_tts_text(text)
    if not tts_text:
        raise ValueError("Translated text is empty after cleaning for TTS")

    used_lang = requested_lang
    try:
        samples, sample_rate = kokoro.create(tts_text, voice=voice, speed=speed, lang=requested_lang)
    except Exception:
        # Fallback to English voice settings if the requested language/voice combo fails.
        used_lang = "en-us"
        samples, sample_rate = kokoro.create(tts_text, voice=voice, speed=speed, lang="en-us")

    buffer = io.BytesIO()
    sf.write(buffer, samples, sample_rate, format="WAV")
    audio_bytes = buffer.getvalue()
    return base64.b64encode(audio_bytes).decode("utf-8"), "audio/wav", used_lang


def process_speech_pipeline(
    *,
    file_name: str,
    file_bytes: bytes,
    target_language: str,
) -> SpeechPipelineResponse:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment")

    if not file_bytes:
        raise ValueError("Uploaded audio file is empty")

    client = Groq(api_key=api_key)

    resolved_target_language = target_language.strip() or "English"

    source_text, stt_provider = _transcribe_audio_bytes(file_name, file_bytes, client=client)
    if not source_text:
        raise ValueError("No speech detected in uploaded audio")

    english_text = _translate_text_with_groq(
        client,
        source_text,
        "English",
        source_hint="auto-detected by faster-whisper",
    )

    target_code = _lang_to_code(resolved_target_language)
    is_english_target = _is_english_target(resolved_target_language)

    if is_english_target:
        translated_text = english_text
        translation_provider = "groq_english_bridge"
    elif target_code:
        try:
            translated_text = _lingva_translate(english_text, "en", target_code)
            translation_provider = "lingva"
        except Exception:
            translated_text = _translate_text_with_groq(
                client,
                english_text,
                resolved_target_language,
                source_hint="English",
            )
            translation_provider = "groq_fallback"
    else:
        translated_text = _translate_text_with_groq(
            client,
            english_text,
            resolved_target_language,
            source_hint="English",
        )
        translation_provider = "groq_custom_target"

    tts_error = ""
    try:
        audio_base64, audio_mime_type, tts_lang_used = _synthesize_tts_base64(
            translated_text, resolved_target_language
        )
    except Exception as exc:
        # Keep text pipeline successful even if TTS assets are not configured yet.
        audio_base64 = ""
        audio_mime_type = "audio/wav"
        tts_lang_used = "none"
        tts_error = str(exc)

    return SpeechPipelineResponse(
        source_text=source_text,
        english_text=english_text,
        translated_text=translated_text,
        target_language=resolved_target_language,
        audio_base64=audio_base64,
        audio_mime_type=audio_mime_type,
        metadata={
            "stt_provider": stt_provider,
            "translation_provider": translation_provider,
            "target_language_code": target_code or ("en" if is_english_target else "custom"),
            "tts_provider": "kokoro_onnx",
            "tts_language_used": tts_lang_used,
            "tts_available": bool(audio_base64),
            "tts_error": tts_error,
        },
    )
