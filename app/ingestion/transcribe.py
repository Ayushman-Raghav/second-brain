from loguru import logger


def transcribe(audio_path: str) -> str:
    """Transcribe an audio file to text using faster-whisper.

    Raises RuntimeError with install instructions if faster-whisper is absent.
    On first use with a new model size, weights are downloaded from HuggingFace.
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "faster-whisper is not installed. "
            "Install it with: pip install faster-whisper\n"
            "On first run the 'base' model weights (~150 MB) are downloaded from HuggingFace."
        ) from exc

    logger.info(f"Transcribing audio: {audio_path}")
    model = WhisperModel("base", device="cpu", compute_type="int8")
    segments, info = model.transcribe(audio_path, beam_size=5)
    transcript = " ".join(seg.text.strip() for seg in segments)
    logger.info(
        f"Transcription complete: {info.duration:.1f}s audio → {len(transcript)} chars"
    )
    return transcript
