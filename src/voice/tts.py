"""Text-to-Speech (gTTS MP3 + browser speechSynthesis fallback)."""

from __future__ import annotations

import io
import json
import logging
from dataclasses import dataclass

from gtts import gTTS

logger = logging.getLogger(__name__)

TTS_LANGUAGE_MAP = {
    "Auto": "en",
    "English": "en",
    "Hindi": "hi",
    "Kannada": "kn",
}


@dataclass
class TTSResult:
    """Result of synthesizing speech audio."""

    audio_bytes: bytes | None
    language_code: str
    spoken_text: str
    used_fallback: bool = False
    error: str | None = None


def synthesize_speech_mp3(
    text: str,
    language: str = "English",
    slow: bool = False,
) -> TTSResult:
    """Generate MP3 bytes via gTTS for English (`en`), Hindi (`hi`), or Kannada (`kn`)."""
    lang_code = TTS_LANGUAGE_MAP.get(language, language if language in {"en", "hi", "kn"} else "en")
    cleaned = (text or "").strip()
    if not cleaned:
        return TTSResult(
            audio_bytes=None,
            language_code=lang_code,
            spoken_text="",
            used_fallback=True,
            error="Empty text for TTS.",
        )
    try:
        buf = io.BytesIO()
        tts = gTTS(text=cleaned, lang=lang_code, slow=slow)
        tts.write_to_fp(buf)
        buf.seek(0)
        return TTSResult(
            audio_bytes=buf.read(),
            language_code=lang_code,
            spoken_text=cleaned,
            used_fallback=False,
        )
    except Exception as exc:
        logger.warning("gTTS failed (%s); browser speechSynthesis fallback ready.", exc)
        return TTSResult(
            audio_bytes=None,
            language_code=lang_code,
            spoken_text=cleaned,
            used_fallback=True,
            error=str(exc),
        )


def build_browser_speech_html(
    text: str,
    language_code: str = "en",
    rate: float = 1.0,
    autoplay: bool = False,
) -> str:
    """Build lightweight HTML/JS widget for browser Web Speech API fallback & controls."""
    lang_bcp47 = {"en": "en-US", "hi": "hi-IN", "kn": "kn-IN"}.get(language_code, "en-US")
    payload = json.dumps(text)
    rate_clamped = max(0.6, min(1.8, float(rate)))
    auto_js = "speakText();" if autoplay else ""

    return f"""
<div style="display:flex;align-items:center;gap:8px;font-family:sans-serif;padding:4px 0;">
  <button onclick="speakText()" style="padding:4px 10px;border-radius:6px;border:1px solid #cbd5e1;background:#eff6ff;cursor:pointer;">
    Speak (Browser)
  </button>
  <button onclick="stopSpeech()" style="padding:4px 10px;border-radius:6px;border:1px solid #cbd5e1;background:#fff;cursor:pointer;">
    Stop
  </button>
  <span id="tts-status" style="font-size:12px;color:#475569;">Ready ({lang_bcp47}, {rate_clamped:.1f}x)</span>
</div>
<script>
const _text = {payload};
function speakText() {{
  if (!('speechSynthesis' in window)) {{
    document.getElementById('tts-status').innerText = 'Browser speechSynthesis unsupported';
    return;
  }}
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(_text);
  utter.lang = '{lang_bcp47}';
  utter.rate = {rate_clamped};
  utter.onstart = () => document.getElementById('tts-status').innerText = 'Speaking...';
  utter.onend = () => document.getElementById('tts-status').innerText = 'Done';
  window.speechSynthesis.speak(utter);
}}
function stopSpeech() {{
  if ('speechSynthesis' in window) {{
    window.speechSynthesis.cancel();
    document.getElementById('tts-status').innerText = 'Stopped';
  }}
}}
{auto_js}
</script>
"""
