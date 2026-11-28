import numpy as np
from faster_whisper import WhisperModel

print("Loading Whisper STT model...")
stt_model = WhisperModel("base", device="cpu", compute_type="int8")

def transcribe_pcm(pcm_bytes: bytes, language: str = "en") -> str:
    """Mengubah audio rekaman Push-to-Talk (16kHz, Mono, 16-bit) menjadi teks via Whisper."""
    if not pcm_bytes:
        return ""

    audio_array = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0

    segments, _ = stt_model.transcribe(
        audio_array,
        language=language,
        beam_size=5,
        vad_filter=False
    )

    return " ".join(segment.text.strip() for segment in segments).strip()