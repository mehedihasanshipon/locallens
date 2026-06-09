"""Speech-to-text via local Whisper (tiny model).

`whisper-tiny` is ~75MB on disk, runs CPU-only on M2 in ~1-2s for short clips.
Lazy-loaded on first call so import cost stays cheap.

Disable by setting `transcribe.enabled: false` in config.yaml.
"""
from __future__ import annotations

import logging
import tempfile
from functools import lru_cache
from pathlib import Path

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _get_model():
    """Load Whisper-tiny once. First call downloads model (~75MB) to ~/.cache/whisper/."""
    import whisper
    log.info("loading whisper-tiny model (first call may download ~75MB)")
    return whisper.load_model("tiny")


def transcribe_audio_bytes(data: bytes, *, content_type: str = "audio/webm") -> str:
    """Transcribe an audio blob. Whisper needs a file path, so write to /tmp first.

    Browser MediaRecorder typically emits webm/opus or mp4. Whisper handles both
    via ffmpeg (bundled with the openai-whisper package's ffmpeg-python dep, but
    requires `ffmpeg` binary on system PATH). Errors are caught and returned as ''.
    """
    suffix = ".webm" if "webm" in content_type else ".m4a" if "mp4" in content_type else ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = Path(f.name)

    try:
        result = _get_model().transcribe(str(path), fp16=False, language="en")
        return str(result.get("text", "")).strip()
    except Exception as e:
        log.warning("transcription failed: %s", e)
        return ""
    finally:
        try:
            path.unlink()
        except OSError:
            pass
