import os
import re
import tempfile
import time
from pathlib import Path
import json
from typing import Any

from faster_whisper import WhisperModel
from groq import Groq

from app.schemas import VideoLocalizationResponse, VideoSubtitleResponse, VideoSubtitleSegment

_video_whisper_model: WhisperModel | None = None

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
    "german": "de",
    "turkish": "tr",
    "portuguese": "pt",
}


def _get_video_whisper_model() -> WhisperModel:
    global _video_whisper_model

    if _video_whisper_model is not None:
        return _video_whisper_model

    model_size = os.getenv("VIDEO_WHISPER_MODEL_SIZE", os.getenv("WHISPER_MODEL_SIZE", "base"))
    device = os.getenv("VIDEO_WHISPER_DEVICE", os.getenv("WHISPER_DEVICE", "cpu"))
    compute_type = os.getenv(
        "VIDEO_WHISPER_COMPUTE_TYPE", os.getenv("WHISPER_COMPUTE_TYPE", "int8")
    )

    try:
        _video_whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
        return _video_whisper_model
    except Exception as exc:
        raise ValueError(f"Failed to initialize video Whisper model: {exc}") from exc


def _safe_base_name(file_name: str) -> str:
    stem = Path(file_name or "video").stem
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", stem).strip("._")
    return normalized or "video"


def _video_suffix(file_name: str) -> str:
    suffix = Path(file_name or "").suffix.lower()
    allowed = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
    if suffix in allowed:
        return suffix
    return ".mp4"


def _safe_lang_token(language: str) -> str:
    key = (language or "").strip().lower()
    if key in LANGUAGE_NAME_TO_CODE:
        return LANGUAGE_NAME_TO_CODE[key]
    if len(key) == 2 and key.isalpha():
        return key
    sanitized = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
    return sanitized[:24] or "target"


def _temp_dir() -> Path:
    directory = Path(__file__).resolve().parents[2] / "temp"
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _subtitle_file_path(base_name: str) -> Path:
    directory = _temp_dir()
    file_path = directory / f"subtitles_{base_name}.txt"
    if file_path.exists():
        file_path = directory / f"subtitles_{base_name}_{int(time.time())}.txt"
    return file_path


def _translated_subtitle_file_path(base_name: str, lang_token: str) -> Path:
    directory = _temp_dir()
    file_path = directory / f"subtitles_{base_name}_{lang_token}.txt"
    if file_path.exists():
        file_path = directory / f"subtitles_{base_name}_{lang_token}_{int(time.time())}.txt"
    return file_path


def _localized_video_file_path(base_name: str, lang_token: str) -> Path:
    directory = _temp_dir()
    file_path = directory / f"localized_{base_name}_{lang_token}.mp4"
    if file_path.exists():
        file_path = directory / f"localized_{base_name}_{lang_token}_{int(time.time())}.mp4"
    return file_path


def _parse_json_payload(text: str) -> Any:
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("[")
        end = cleaned.rfind("]")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _translate_single_text(client: Groq, text: str, target_language: str) -> str:
    if not text.strip():
        return text

    prompt = (
        f"Translate the following text into {target_language}. "
        "Return only the translated text."
    )
    completion = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0,
        top_p=1,
        max_completion_tokens=512,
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


def _translate_batch(client: Groq, texts: list[str], target_language: str) -> list[str]:
    if not texts:
        return []

    payload = json.dumps(texts, ensure_ascii=False)
    prompt = (
        f"Translate every item in this JSON array to {target_language}. "
        "Return only a strict JSON array of translated strings in the same order and same length."
    )

    completion = client.chat.completions.create(
        model="meta-llama/llama-4-scout-17b-16e-instruct",
        temperature=0,
        top_p=1,
        max_completion_tokens=2048,
        stream=False,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "text", "text": payload},
                ],
            }
        ],
    )
    content = completion.choices[0].message.content or ""
    parsed = _parse_json_payload(content)
    if not isinstance(parsed, list):
        raise ValueError("Translation model did not return a JSON array")

    translated = [str(item).strip() for item in parsed]
    if len(translated) != len(texts):
        raise ValueError("Translated segment count mismatch")
    return [item or source for item, source in zip(translated, texts)]


def _is_english_target(target_language: str) -> bool:
    key = (target_language or "").strip().lower()
    return key in {"english", "en", "en-us", "en-gb"}


def _translate_texts(texts: list[str], target_language: str) -> tuple[list[str], str]:
    if _is_english_target(target_language):
        return texts, "identity_english"

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment for video subtitle translation")

    client = Groq(api_key=api_key)
    translated_all: list[str] = []
    provider = "groq_batch"

    current_batch: list[str] = []
    current_chars = 0
    max_batch_chars = 2600

    try:
        for text in texts:
            if current_batch and current_chars + len(text) > max_batch_chars:
                translated_all.extend(_translate_batch(client, current_batch, target_language))
                current_batch = []
                current_chars = 0

            current_batch.append(text)
            current_chars += len(text)

        if current_batch:
            translated_all.extend(_translate_batch(client, current_batch, target_language))
    except Exception:
        provider = "groq_single_fallback"
        translated_all = [_translate_single_text(client, text, target_language) for text in texts]

    return translated_all, provider


def _collect_transcript_segments(input_path: Path) -> tuple[list[VideoSubtitleSegment], Any]:
    model = _get_video_whisper_model()
    segments_iter, info = model.transcribe(str(input_path), beam_size=5, vad_filter=True)

    segments: list[VideoSubtitleSegment] = []
    for segment in segments_iter:
        text = (segment.text or "").strip()
        if not text:
            continue

        start = float(max(0.0, segment.start))
        end = float(max(start, segment.end))
        segments.append(VideoSubtitleSegment(start=start, end=end, text=text))

    return segments, info


def _segments_to_text_lines(segments: list[VideoSubtitleSegment]) -> list[str]:
    return [f"[{item.start:.2f} -> {item.end:.2f}] {item.text}" for item in segments]


def _import_moviepy_components():
    try:
        from moviepy import CompositeVideoClip, TextClip, VideoFileClip

        return VideoFileClip, TextClip, CompositeVideoClip
    except Exception:
        try:
            from moviepy.editor import CompositeVideoClip, TextClip, VideoFileClip

            return VideoFileClip, TextClip, CompositeVideoClip
        except Exception as exc:
            raise ValueError(
                "MoviePy is not installed. Install dependencies with pip install -r requirements.txt"
            ) from exc


def _apply_position(clip, position):
    if hasattr(clip, "set_position"):
        return clip.set_position(position)
    return clip.with_position(position)


def _apply_timing(clip, start: float, duration: float):
    if hasattr(clip, "set_start"):
        clip = clip.set_start(start)
    else:
        clip = clip.with_start(start)

    if hasattr(clip, "set_duration"):
        clip = clip.set_duration(duration)
    else:
        clip = clip.with_duration(duration)

    return clip


def _mute_video_clip(video_clip):
    if hasattr(video_clip, "without_audio"):
        return video_clip.without_audio()
    return video_clip.set_audio(None)


def _build_text_clip(TextClip, text: str, max_width: int, font_size: int):
    fonts = [
        os.getenv("VIDEO_SUBTITLE_FONT", "Arial"),
        "DejaVu-Sans",
        None,
    ]
    variants = [
        {
            "txt": text,
            "fontsize": font_size,
            "color": "white",
            "stroke_color": "black",
            "stroke_width": 2,
            "method": "caption",
            "size": (max_width, None),
            "align": "center",
        },
        {
            "text": text,
            "font_size": font_size,
            "color": "white",
            "stroke_color": "black",
            "stroke_width": 2,
            "method": "caption",
            "size": (max_width, None),
            "text_align": "center",
        },
    ]

    last_error: Exception | None = None
    for font in fonts:
        for base_kwargs in variants:
            kwargs = dict(base_kwargs)
            if font:
                kwargs["font"] = font
            try:
                return TextClip(**kwargs)
            except Exception as exc:
                last_error = exc
                continue

    if last_error:
        raise ValueError(f"Unable to render subtitle text clip: {last_error}") from last_error
    raise ValueError("Unable to render subtitle text clip")


def _safe_close_clip(clip) -> None:
    close_method = getattr(clip, "close", None)
    if callable(close_method):
        try:
            close_method()
        except Exception:
            pass


def _render_localized_video(
    *,
    input_path: Path,
    output_path: Path,
    translated_segments: list[VideoSubtitleSegment],
) -> None:
    VideoFileClip, TextClip, CompositeVideoClip = _import_moviepy_components()

    try:
        font_size = int(os.getenv("VIDEO_SUBTITLE_FONT_SIZE", "42"))
    except ValueError:
        font_size = 42

    video_clip = None
    base_clip = None
    final_clip = None
    subtitle_clips: list[Any] = []

    try:
        video_clip = VideoFileClip(str(input_path))
        base_clip = _mute_video_clip(video_clip)

        max_width = max(320, int(video_clip.w * 0.85))
        y_position = int(video_clip.h * 0.82)

        for segment in translated_segments:
            text = (segment.text or "").strip()
            if not text:
                continue

            start = float(max(0.0, segment.start))
            duration = max(0.45, float(segment.end - segment.start))

            text_clip = _build_text_clip(TextClip, text, max_width, font_size)
            text_clip = _apply_position(text_clip, ("center", y_position))
            text_clip = _apply_timing(text_clip, start, duration)
            subtitle_clips.append(text_clip)

        layers = [base_clip, *subtitle_clips] if subtitle_clips else [base_clip]
        final_clip = CompositeVideoClip(layers)
        fps = float(getattr(video_clip, "fps", 0) or 24)

        final_clip.write_videofile(
            str(output_path),
            codec="libx264",
            audio=False,
            fps=fps,
            preset="ultrafast",
            threads=2,
            logger=None,
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Localized video rendering failed: {exc}") from exc
    finally:
        for clip in subtitle_clips:
            _safe_close_clip(clip)
        if final_clip is not None:
            _safe_close_clip(final_clip)
        if base_clip is not None and base_clip is not video_clip:
            _safe_close_clip(base_clip)
        if video_clip is not None:
            _safe_close_clip(video_clip)


def process_video_subtitles(*, file_name: str, file_bytes: bytes) -> VideoSubtitleResponse:
    if not file_bytes:
        raise ValueError("Uploaded video file is empty")

    suffix = _video_suffix(file_name)
    input_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=_temp_dir()) as tmp:
            tmp.write(file_bytes)
            input_path = Path(tmp.name)

        segments, info = _collect_transcript_segments(input_path)
        lines = _segments_to_text_lines(segments)

        if not segments:
            raise ValueError("No speech subtitles detected in uploaded video")

        subtitle_path = _subtitle_file_path(_safe_base_name(file_name))
        subtitle_text = "\n".join(lines)
        subtitle_path.write_text(subtitle_text, encoding="utf-8")

        return VideoSubtitleResponse(
            filename=file_name,
            subtitle_file=str(subtitle_path),
            subtitle_text=subtitle_text,
            segment_count=len(segments),
            segments=segments,
            metadata={
                "transcriber": "faster-whisper",
                "model_size": os.getenv(
                    "VIDEO_WHISPER_MODEL_SIZE", os.getenv("WHISPER_MODEL_SIZE", "base")
                ),
                "detected_language": getattr(info, "language", "unknown"),
                "audio_duration_seconds": float(getattr(info, "duration", 0.0) or 0.0),
            },
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Video subtitle processing failed: {exc}") from exc
    finally:
        if input_path and input_path.exists():
            try:
                input_path.unlink()
            except OSError:
                pass


def process_video_localization(
    *,
    file_name: str,
    file_bytes: bytes,
    target_language: str,
) -> VideoLocalizationResponse:
    if not file_bytes:
        raise ValueError("Uploaded video file is empty")

    resolved_target_language = (target_language or "").strip() or "English"

    suffix = _video_suffix(file_name)
    input_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, dir=_temp_dir()) as tmp:
            tmp.write(file_bytes)
            input_path = Path(tmp.name)

        segments, info = _collect_transcript_segments(input_path)
        if not segments:
            raise ValueError("No speech subtitles detected in uploaded video")

        source_lines = _segments_to_text_lines(segments)
        source_subtitle_text = "\n".join(source_lines)

        base_name = _safe_base_name(file_name)
        source_subtitle_path = _subtitle_file_path(base_name)
        source_subtitle_path.write_text(source_subtitle_text, encoding="utf-8")

        translated_texts, translation_provider = _translate_texts(
            [item.text for item in segments],
            resolved_target_language,
        )

        translated_segments = [
            VideoSubtitleSegment(start=item.start, end=item.end, text=text)
            for item, text in zip(segments, translated_texts)
        ]

        lang_token = _safe_lang_token(resolved_target_language)
        translated_subtitle_path = _translated_subtitle_file_path(base_name, lang_token)
        translated_lines = _segments_to_text_lines(translated_segments)
        translated_subtitle_text = "\n".join(translated_lines)
        translated_subtitle_path.write_text(translated_subtitle_text, encoding="utf-8")

        localized_video_path = _localized_video_file_path(base_name, lang_token)
        _render_localized_video(
            input_path=input_path,
            output_path=localized_video_path,
            translated_segments=translated_segments,
        )

        return VideoLocalizationResponse(
            filename=file_name,
            target_language=resolved_target_language,
            subtitle_file=str(source_subtitle_path),
            translated_subtitle_file=str(translated_subtitle_path),
            localized_video_file=str(localized_video_path),
            download_url=f"/api/video/download/{localized_video_path.name}",
            subtitle_text=source_subtitle_text,
            translated_subtitle_text=translated_subtitle_text,
            segment_count=len(translated_segments),
            segments=segments,
            translated_segments=translated_segments,
            metadata={
                "transcriber": "faster-whisper",
                "translation_provider": translation_provider,
                "detected_language": getattr(info, "language", "unknown"),
                "audio_duration_seconds": float(getattr(info, "duration", 0.0) or 0.0),
                "target_language_code": lang_token,
                "audio_removed": True,
            },
        )
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Video localization failed: {exc}") from exc
    finally:
        if input_path and input_path.exists():
            try:
                input_path.unlink()
            except OSError:
                pass
