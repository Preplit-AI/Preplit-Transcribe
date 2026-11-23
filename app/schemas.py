from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class TranscriptSegment(BaseModel):
    start: float = Field(..., ge=0.0, description="Segment start time in original audio (seconds)")
    end: float = Field(..., ge=0.0, description="Segment end time in original audio (seconds)")
    text: str


class TermItem(BaseModel):
    term: str
    original_script: str | None = None
    meaning: str = ""

    @field_validator("term", "meaning", mode="before")
    @classmethod
    def _null_str_to_empty(cls, value: object) -> object:
        if value is None:
            return ""
        return value


class LectureSummary(BaseModel):
    title: str = "Lecture Summary"
    tldr: str = ""
    key_points: list[str] = Field(default_factory=list)
    terminology: list[TermItem] = Field(default_factory=list)
    study_questions: list[str] = Field(default_factory=list)
    action_items: list[str] = Field(default_factory=list)

    @field_validator("title", mode="before")
    @classmethod
    def _coerce_title(cls, value: object) -> object:
        if value is None:
            return "Lecture Summary"
        if isinstance(value, str):
            stripped = value.strip()
            return stripped if stripped else "Lecture Summary"
        return value

    @field_validator("tldr", mode="before")
    @classmethod
    def _coerce_tldr(cls, value: object) -> object:
        if value is None:
            return ""
        return value

    @field_validator("terminology", mode="before")
    @classmethod
    def _null_terms_to_empty(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, list):
            return [item for item in value if item is not None]
        return value

    @field_validator("key_points", "study_questions", "action_items", mode="before")
    @classmethod
    def _null_list_to_empty(cls, value: object) -> object:
        if value is None:
            return []
        if isinstance(value, list):
            return [str(x).strip() for x in value if x is not None and str(x).strip()]
        return value


class AudioStats(BaseModel):
    original_duration_seconds: float = Field(..., ge=0.0)
    trimmed_duration_seconds: float = Field(..., ge=0.0)
    silence_removed_seconds: float = Field(..., ge=0.0)
    silence_removed_percent: float = Field(..., ge=0.0, le=100.0)
    speech_segments_count: int = Field(..., ge=0)


class LanguageOption(BaseModel):
    code: str
    value: str
    label: str


class TranscribeResponse(BaseModel):
    detected_language: str | None = None
    language_probability: float | None = Field(default=None, ge=0.0, le=1.0)
    summary_language: str
    no_speech_detected: bool = False
    full_text: str
    translated_text: str | None = None
    segments: list[TranscriptSegment] = Field(default_factory=list)
    summary: LectureSummary | None = None
    audio_stats: AudioStats
    audio_deleted: bool
    r2_deleted: bool = True
    provider: str
    modal_gpu: str | None = None
    modal_processing_seconds: float | None = Field(default=None, ge=0.0)
    estimated_modal_cost_usd: float | None = Field(default=None, ge=0.0)
    warnings: list[str] = Field(default_factory=list)


class TestRunItem(BaseModel):
    __test__ = False  # stop pytest from collecting this

    id: str
    created_at: float
    filename: str
    result: TranscribeResponse


class JobCreateResponse(BaseModel):
    job_id: str
    status: str
    stage: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    stage: str
    created_at: float
    updated_at: float
    audio_stats: AudioStats | None = None
    result: TranscribeResponse | None = None
    error: str | None = None


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=128)
    password: str = Field(..., min_length=1, max_length=256)
