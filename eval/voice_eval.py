"""Voice AI evaluation: measures TTS latency across EN/HI/KN and STT latency/WER if voice samples exist."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd

from src.config import PROJECT_ROOT, AppConfig
from src.voice.spoken_text import to_concise_spoken
from src.voice.stt import transcribe_audio_bytes
from src.voice.tts import synthesize_speech_mp3

RESULTS_DIR = PROJECT_ROOT / "results"
VOICE_SAMPLES_DIR = PROJECT_ROOT / "data" / "voice_samples"


def _word_error_rate(reference: str, hypothesis: str) -> float:
    ref_words = reference.lower().split()
    hyp_words = hypothesis.lower().split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    # Classic Levenshtein distance on word tokens
    dp = [[0] * (len(hyp_words) + 1) for _ in range(len(ref_words) + 1)]
    for i in range(len(ref_words) + 1):
        dp[i][0] = i
    for j in range(len(hyp_words) + 1):
        dp[0][j] = j
    for i in range(1, len(ref_words) + 1):
        for j in range(1, len(hyp_words) + 1):
            cost = 0 if ref_words[i - 1] == hyp_words[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[len(ref_words)][len(hyp_words)] / len(ref_words)


def run_voice_eval() -> dict:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = AppConfig.from_env()

    sample_answer = (
        "Undergraduate capstone teams receive 150 dollars per semester "
        "[campus_research_policy_2026.pdf p.2], and default chunk size is 800 characters."
    )
    spoken = to_concise_spoken(sample_answer)

    tts_rows = []
    for lang in ("English", "Hindi", "Kannada"):
        t0 = time.perf_counter()
        res = synthesize_speech_mp3(spoken, language=lang)
        ms = (time.perf_counter() - t0) * 1000.0
        tts_rows.append(
            {
                "language": lang,
                "lang_code": res.language_code,
                "latency_ms": round(ms, 2),
                "audio_bytes": len(res.audio_bytes) if res.audio_bytes else 0,
                "used_fallback": res.used_fallback,
                "error": res.error or "",
            }
        )

    stt_rows = []
    wer_note = "No recordings found in data/voice_samples/; STT WER skipped."
    manifest = VOICE_SAMPLES_DIR / "transcripts.json"
    if VOICE_SAMPLES_DIR.exists() and manifest.exists():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
        for item in entries:
            audio_file = VOICE_SAMPLES_DIR / item["file"]
            if not audio_file.exists():
                continue
            t0 = time.perf_counter()
            stt_res = transcribe_audio_bytes(
                audio_file.read_bytes(),
                config=cfg,
                language=item.get("language", "Auto"),
            )
            ms = (time.perf_counter() - t0) * 1000.0
            wer = (
                _word_error_rate(item["gold_transcript"], stt_res.transcript)
                if stt_res.transcript
                else None
            )
            stt_rows.append(
                {
                    "file": item["file"],
                    "language": item.get("language", "Auto"),
                    "backend": stt_res.backend,
                    "latency_ms": round(ms, 2),
                    "wer": round(wer, 4) if wer is not None else None,
                    "error": stt_res.error or "",
                }
            )
        wer_note = f"Evaluated {len(stt_rows)} recording(s) from data/voice_samples/."

    pd.DataFrame(tts_rows).to_csv(RESULTS_DIR / "voice_tts_eval.csv", index=False)
    if stt_rows:
        pd.DataFrame(stt_rows).to_csv(RESULTS_DIR / "voice_stt_eval.csv", index=False)

    summary = {
        "tts": tts_rows,
        "stt": stt_rows,
        "stt_note": wer_note,
    }
    (RESULTS_DIR / "voice_eval.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== Voice TTS Evaluation ===")
    print(pd.DataFrame(tts_rows).to_string(index=False))
    print(f"STT Note: {wer_note}")
    return summary


if __name__ == "__main__":
    run_voice_eval()
