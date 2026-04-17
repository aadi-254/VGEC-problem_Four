import base64
import html
import io
import json
import os
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

from groq import Groq
import pypdfium2 as pdfium

from app.schemas import OCRBlock, OCRResponse


LANGUAGE_NAME_TO_CODE = {
    "auto": "auto",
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

DEFAULT_LINGVA_BASES = [
    "https://lingva.ml",
    "https://lingva.garudalinux.org",
]


def _lang_to_code(language: str) -> str | None:
    key = language.strip().lower()
    if not key:
        return None
    if key in LANGUAGE_NAME_TO_CODE:
        code = LANGUAGE_NAME_TO_CODE[key]
        return None if code == "auto" else code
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

    extra = [item.strip() for item in os.getenv("LINGVA_FALLBACK_URLS", "").split(",") if item.strip()]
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


def _to_base64(file_bytes: bytes) -> str:
    return base64.b64encode(file_bytes).decode("utf-8")


def _parse_model_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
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
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start >= 0 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


def _build_prompt(
    include_back_translation: bool,
    page_index: int | None,
) -> str:
    page_context = (
        f"This image represents page {page_index} of a PDF document. "
        if page_index is not None
        else ""
    )
    back_translation_instruction = (
        "Provide back_translated_text for each block by translating translated_text back to the original block language."
        if include_back_translation
        else "Set back_translated_text to null for every block."
    )

    return f"""
You are an OCR + multilingual translation engine.
{page_context}Extract text blocks from the image and preserve rough layout order.
For each block:
- Detect language and confidence in [0,1]
- Auto-detect the source language independently for each block.
- Keep the original text
- Translate to English
- Provide normalized bbox [x, y, width, height] in range [0,1]
{back_translation_instruction}

Return only strict JSON in this exact schema:
{{
  "blocks": [
    {{
      "id": "block-1",
      "language": "Arabic",
      "confidence": 0.98,
      "original_text": "...",
      "translated_text": "...",
      "back_translated_text": null,
      "bbox": [0.10, 0.20, 0.35, 0.08]
    }}
  ],
  "metadata": {{
    "document_language_mix": ["Arabic", "English"]
  }}
}}

Rules:
- Do not include markdown or any extra text.
- Keep blocks ordered top-to-bottom then left-to-right.
- If text is missing, return an empty blocks array.
""".strip()


def _normalize_block(raw: dict[str, Any], default_id: str) -> dict[str, Any]:
    bbox = raw.get("bbox") or [0.0, 0.0, 1.0, 0.0]
    if not isinstance(bbox, list) or len(bbox) != 4:
        bbox = [0.0, 0.0, 1.0, 0.0]
    bbox = [max(0.0, min(1.0, float(v))) for v in bbox]

    confidence = raw.get("confidence", 0.0)
    try:
        confidence = float(confidence)
    except (TypeError, ValueError):
        confidence = 0.0

    return {
        "id": str(raw.get("id") or default_id),
        "language": str(raw.get("language") or "unknown"),
        "confidence": max(0.0, min(1.0, confidence)),
        "original_text": str(
            raw.get("original_text")
            or raw.get("text")
            or raw.get("source_text")
            or ""
        ),
        "translated_text": str(
            raw.get("translated_text")
            or raw.get("translation")
            or raw.get("translated")
            or raw.get("target_text")
            or raw.get("original_text")
            or raw.get("text")
            or ""
        ),
        "back_translated_text": (
            str(raw.get("back_translated_text"))
            if raw.get("back_translated_text") is not None
            else None
        ),
        "bbox": bbox,
    }


def _blocks_from_parsed(parsed: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata: dict[str, Any] = {}
    raw_blocks: Any = []

    if isinstance(parsed, dict):
        metadata = parsed.get("metadata", {}) if isinstance(parsed.get("metadata"), dict) else {}
        raw_blocks = (
            parsed.get("blocks")
            or parsed.get("text_blocks")
            or parsed.get("results")
            or []
        )

        if not raw_blocks:
            single_text = (
                parsed.get("translated_text")
                or parsed.get("translation")
                or parsed.get("text")
                or ""
            )
            if single_text:
                raw_blocks = [
                    {
                        "id": "block-1",
                        "language": parsed.get("language", "unknown"),
                        "confidence": parsed.get("confidence", 0.0),
                        "original_text": parsed.get("original_text", ""),
                        "translated_text": single_text,
                        "bbox": parsed.get("bbox", [0.0, 0.0, 1.0, 1.0]),
                    }
                ]
    elif isinstance(parsed, list):
        raw_blocks = parsed

    blocks: list[dict[str, Any]] = []
    if isinstance(raw_blocks, list):
        for idx, raw in enumerate(raw_blocks, start=1):
            if isinstance(raw, dict):
                blocks.append(_normalize_block(raw, f"block-{idx}"))
            elif isinstance(raw, str) and raw.strip():
                blocks.append(
                    _normalize_block(
                        {
                            "id": f"block-{idx}",
                            "language": "unknown",
                            "confidence": 0.0,
                            "original_text": raw.strip(),
                            "translated_text": raw.strip(),
                            "bbox": [0.0, 0.0, 1.0, 1.0],
                        },
                        f"block-{idx}",
                    )
                )

    return blocks, metadata


def _groq_ocr_blocks(
    client: Groq,
    image_bytes: bytes,
    mime_type: str,
    target_language: str,
    include_back_translation: bool,
    page_index: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    data_url = f"data:{mime_type};base64,{_to_base64(image_bytes)}"
    prompt = _build_prompt(
        include_back_translation,
        page_index,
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
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ],
    )

    content = completion.choices[0].message.content or ""
    if not content.strip():
        raise ValueError("Groq returned an empty OCR response")

    try:
        parsed = _parse_model_json(content)
        blocks, metadata = _blocks_from_parsed(parsed)
    except Exception:
        blocks = _blocks_from_parsed([content])[0]
        metadata = {"parse_fallback": True}

    if not blocks:
        blocks = _blocks_from_parsed([content])[0]
        metadata["parse_fallback"] = True

    return blocks, metadata


def _pdf_to_png_images(file_bytes: bytes, max_pages: int = 5) -> tuple[list[bytes], int]:
    try:
        pdf = pdfium.PdfDocument(file_bytes)
    except Exception as exc:
        raise ValueError("Invalid PDF file") from exc

    total_pages = len(pdf)
    page_count = min(total_pages, max_pages)
    images: list[bytes] = []

    for page_index in range(page_count):
        page = pdf[page_index]
        bitmap = page.render(scale=2.0)
        pil_image = bitmap.to_pil()

        buffer = io.BytesIO()
        pil_image.save(buffer, format="PNG")
        images.append(buffer.getvalue())

        bitmap.close()
        page.close()

    pdf.close()
    return images, total_pages


def process_with_groq(
    *,
    file_name: str,
    mime_type: str,
    file_bytes: bytes,
    target_language: str,
    include_back_translation: bool,
) -> OCRResponse:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Missing GROQ_API_KEY in environment")

    client = Groq(api_key=api_key)

    blocks_raw: list[dict[str, Any]] = []
    metadata: dict[str, Any] = {
        "provider": "groq",
        "model": "meta-llama/llama-4-scout-17b-16e-instruct",
    }

    if mime_type == "application/pdf":
        page_images, total_pages = _pdf_to_png_images(file_bytes)
        if not page_images:
            raise ValueError("PDF has no readable pages")

        for page_index, image_bytes in enumerate(page_images, start=1):
            page_blocks, page_metadata = _groq_ocr_blocks(
                client=client,
                image_bytes=image_bytes,
                mime_type="image/png",
                target_language=target_language,
                include_back_translation=include_back_translation,
                page_index=page_index,
            )
            for idx, block in enumerate(page_blocks, start=1):
                block["id"] = f"page-{page_index}-block-{idx}"
                blocks_raw.append(block)

            page_languages = page_metadata.get("document_language_mix")
            if isinstance(page_languages, list):
                metadata.setdefault("page_language_mix", {})[str(page_index)] = page_languages

        metadata["pdf_pages_total"] = total_pages
        metadata["pdf_pages_processed"] = len(page_images)
        metadata["pdf_page_limit"] = 5
        if total_pages > len(page_images):
            metadata["notes"] = "Processed first 5 pages only."
    else:
        blocks_raw, page_metadata = _groq_ocr_blocks(
            client=client,
            image_bytes=file_bytes,
            mime_type=mime_type,
            target_language=target_language,
            include_back_translation=include_back_translation,
            page_index=None,
        )
        for k, v in page_metadata.items():
            if k != "document_language_mix":
                metadata[k] = v

    blocks = [OCRBlock(**block) for block in blocks_raw]

    resolved_target_language = target_language.strip() or "English"
    target_code = _lang_to_code(resolved_target_language)
    is_english_target = _is_english_target(resolved_target_language)
    lingva_successes = 0
    lingva_failures = 0
    groq_text_fallbacks = 0
    if not is_english_target:
        for block in blocks:
            english_text = (block.translated_text or "").strip()
            if not english_text:
                english_text = _translate_text_with_groq(
                    client,
                    block.original_text,
                    "English",
                    source_hint=block.language,
                )
            if target_code:
                try:
                    target_text = _lingva_translate(english_text, "en", target_code)
                    block.translated_text = target_text or english_text
                    lingva_successes += 1
                    continue
                except Exception:
                    lingva_failures += 1

            # Fallback to Groq text translation so users still get target language output.
            groq_text_fallbacks += 1
            block.translated_text = _translate_text_with_groq(
                client,
                english_text,
                resolved_target_language,
                source_hint="English",
            )

    language_mix = sorted({b.language for b in blocks if b.language})
    metadata["document_language_mix"] = language_mix
    metadata["target_language_code"] = target_code or ("en" if is_english_target else "custom")
    if is_english_target:
        metadata["translation_pipeline"] = "ocr_to_english"
    elif target_code:
        metadata["translation_pipeline"] = "ocr_to_english_then_lingva_or_groq_fallback"
        metadata["lingva_target_code"] = target_code
        metadata["lingva_successes"] = lingva_successes
        metadata["lingva_failures"] = lingva_failures
        metadata["groq_text_fallbacks"] = groq_text_fallbacks
    else:
        metadata["translation_pipeline"] = "ocr_to_english_then_groq_to_custom_target"
        metadata["groq_text_fallbacks"] = groq_text_fallbacks

    extracted_segments = [
        (block.original_text.strip() or block.translated_text.strip())
        for block in blocks
        if (block.original_text.strip() or block.translated_text.strip())
    ]
    translated_segments = [
        block.translated_text.strip() for block in blocks if block.translated_text.strip()
    ]

    return OCRResponse(
        filename=file_name,
        mime_type=mime_type,
        source_language="Auto",
        target_language=resolved_target_language,
        extracted_text="\n\n".join(extracted_segments),
        translated_text="\n\n".join(translated_segments),
        blocks=blocks,
        metadata=metadata,
    )


def fetch_text_with_groq(
    *,
    file_name: str,
    mime_type: str,
    file_bytes: bytes,
) -> dict[str, Any]:
    # Reuse OCR extraction with English as internal bridge, then return original extracted text.
    ocr_result = process_with_groq(
        file_name=file_name,
        mime_type=mime_type,
        file_bytes=file_bytes,
        target_language="English",
        include_back_translation=False,
    )

    return {
        "filename": ocr_result.filename,
        "mime_type": ocr_result.mime_type,
        "source_language": "Auto",
        "text": ocr_result.extracted_text,
        "blocks": [
            {
                "id": block.id,
                "language": block.language,
                "confidence": block.confidence,
                "text": block.original_text.strip() or block.translated_text.strip(),
                "bbox": block.bbox,
            }
            for block in ocr_result.blocks
        ],
        "metadata": {
            **ocr_result.metadata,
            "mode": "text_only",
            "block_count": len(ocr_result.blocks),
        },
    }
