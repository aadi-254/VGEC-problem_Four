from typing import Any

from pydantic import BaseModel, Field


class OCRBlock(BaseModel):
    id: str = Field(description="Unique block id")
    language: str = Field(description="Detected language code or label")
    confidence: float = Field(ge=0.0, le=1.0, description="Language detection confidence")
    original_text: str = Field(description="Original extracted text")
    translated_text: str = Field(description="Translated text")
    back_translated_text: str | None = Field(default=None, description="Optional back translation")
    bbox: list[float] = Field(
        description="Normalized bounding box [x, y, width, height] with 0-1 values"
    )


class OCRResponse(BaseModel):
    filename: str
    mime_type: str
    source_language: str
    target_language: str
    extracted_text: str = ""
    translated_text: str = ""
    blocks: list[OCRBlock]
    metadata: dict[str, Any] = Field(default_factory=dict)


class SpeechPipelineResponse(BaseModel):
    source_text: str
    english_text: str
    translated_text: str
    target_language: str
    audio_base64: str
    audio_mime_type: str = "audio/wav"
    metadata: dict[str, Any] = Field(default_factory=dict)


class VideoSubtitleSegment(BaseModel):
    start: float
    end: float
    text: str


class VideoSubtitleResponse(BaseModel):
    filename: str
    subtitle_file: str
    subtitle_text: str
    segment_count: int
    segments: list[VideoSubtitleSegment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VideoLocalizationResponse(BaseModel):
    filename: str
    target_language: str
    subtitle_file: str
    translated_subtitle_file: str
    localized_video_file: str
    download_url: str
    subtitle_text: str
    translated_subtitle_text: str
    segment_count: int
    segments: list[VideoSubtitleSegment] = Field(default_factory=list)
    translated_segments: list[VideoSubtitleSegment] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
