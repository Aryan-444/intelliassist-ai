"""Speech-to-Text (STT) supporting Gemini Audio API (lite) and faster-whisper (full).

Browser-captured audio bytes are transcribed and any temporary audio file is
immediately deleted in a `finally` block so recordings are never retained.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass

from src.config import AppConfig

logger = logging.getLogger(__name__)

STT_LANGUAGE_HINTS = {
    "Auto": "auto-detect (English, Hindi, or Kannada)",
    "English": "English (en)",
    "Hindi": "Hindi (hi)",
    "Kannada": "Kannada (kn)",
}

WHISPER_LANG_CODES = {
    "Auto": None,
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
}


@dataclass
class STTResult:
    """Transcription output metadata."""

    transcript: str
    backend: str
    language: str
    error: str | None = None


def transcribe_audio_bytes(
    audio_bytes: bytes,
    config: AppConfig,
    language: str = "Auto",
    mime_type: str = "audio/wav",
) -> STTResult:
    """Transcribe browser audio bytes and guarantee cleanup of any temp files."""
    if not audio_bytes:
        return STTResult(
            transcript="",
            backend=config.profile,
            language=language,
            error="No audio captured. Please record again.",
        )

    tmp_path: str | None = None
    try:
        if config.profile == "full":
            try:
                from faster_whisper import WhisperModel  # noqa: PLC0415

                suffix = ".wav" if "wav" in mime_type else ".webm"
                fd, tmp_path = tempfile.mkstemp(suffix=suffix)
                os.close(fd)
                with open(tmp_path, "wb") as f:
                    f.write(audio_bytes)

                model = WhisperModel("small", device="cpu", compute_type="int8")
                lang_code = WHISPER_LANG_CODES.get(language)
                segments, info = model.transcribe(tmp_path, language=lang_code)
                text = " ".join(seg.text.strip() for seg in segments).strip()
                return STTResult(
                    transcript=text,
                    backend="faster-whisper",
                    language=getattr(info, "language", language),
                )
            except ImportError:
                logger.info("faster-whisper not installed; using Gemini audio STT.")

        # Lite profile (and fallback): Gemini multimodal audio API
        api_key = config.google_api_key
        if not api_key or api_key.lower().startswith("your_"):
            return STTResult(
                transcript="",
                backend="gemini_audio",
                language=language,
                error="Voice transcription in lite mode requires `GOOGLE_API_KEY` (and `GEMINI_MODEL`) to be set.",
            )
        model_name = config.gemini_model
        if not model_name:
            return STTResult(
                transcript="",
                backend="gemini_audio",
                language=language,
                error="Voice transcription requires `GEMINI_MODEL` to be configured.",
            )

        from google import genai  # noqa: PLC0415
        from google.genai import types  # noqa: PLC0415

        client = genai.Client(api_key=api_key)
        lang_hint = STT_LANGUAGE_HINTS.get(language, language)
        prompt = (
            f"Transcribe this spoken audio accurately into text. "
            f"Expected language: {lang_hint}. Return ONLY the verbatim transcript without quotes or commentary."
        )
        response = client.models.generate_content(
            model=model_name,
            contents=[
                prompt,
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            ],
        )
        transcript = (getattr(response, "text", "") or "").strip()
        return STTResult(
            transcript=transcript,
            backend="gemini_audio",
            language=language,
        )
    except Exception as exc:
        logger.exception("STT failed")
        return STTResult(
            transcript="",
            backend=config.profile,
            language=language,
            error=f"Transcription failed: {exc}",
        )
    finally:
        # Enforce ephemeral audio rule: delete temp file immediately
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
