"""Utilities for transcribing large audio files with OpenAI Whisper."""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

from dotenv import load_dotenv
from openai import OpenAI
from pydub import AudioSegment


# Load environment variables from a local .env if present.
load_dotenv()


class AudioTranscriber:

    """Transcribe large audio files with optional speaker diarization.

    Parameters
    ----------
    model:
        Transcription model (e.g., "gpt-4o-transcribe-diarize" or "whisper-1").
    chunk_duration_minutes:
        Target length for each locally exported chunk in minutes. Keep under the
        25 MB API upload limit; shorter chunks trade latency for more calls.
    temperature:
        Decoding temperature passed to the Transcriptions API.
    language:
        Optional language hint to improve accuracy and latency.
    api_key:
        Optional explicit OpenAI API key. If omitted, the SDK falls back to the
        OPENAI_API_KEY environment variable.
    known_speaker_names / known_speaker_references:
        Optional diarization hints. Names and references must be parallel
        sequences of equal length; references should be data URLs of short
        (2–10s) clips.
    """

    def __init__(
        self,
        *,
        model: str = "gpt-4o-transcribe-diarize",
        chunk_duration_minutes: int = 9,
        temperature: float = 0.0,
        language: Optional[str] = None,
        api_key: Optional[str] = None,
        known_speaker_names: Optional[Sequence[str]] = None,
        known_speaker_references: Optional[Sequence[str]] = None,
    ) -> None:
        self.model = model
        self.chunk_duration_ms = max(1, chunk_duration_minutes) * 60 * 1000
        self.temperature = temperature
        self.language = language
        self.client = OpenAI(api_key=api_key)
        self.known_speaker_names = list(known_speaker_names or [])
        self.known_speaker_references = list(known_speaker_references or [])

        if self.known_speaker_names or self.known_speaker_references:
            if len(self.known_speaker_names) != len(self.known_speaker_references):
                raise ValueError("known_speaker_names and known_speaker_references must align in length")

    def transcribe_file(self, audio_path: Path | str) -> Union[str, List[dict]]:
        """Transcribe a file. Returns text or diarized segments depending on model."""

        path = Path(audio_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"Audio file not found: {path}")

        audio = AudioSegment.from_file(path)
        if len(audio) == 0:
            return ""

        diarizing = self.model.endswith("diarize")

        if diarizing:
            segments: List[dict] = []
            for idx, (chunk, start_ms) in enumerate(self._chunk_audio(audio)):
                chunk_segments = self._transcribe_chunk(chunk, path.suffix, idx, diarizing)
                # Offset segment times by the local chunk start.
                for seg in chunk_segments:
                    seg["start"] = seg.get("start", 0.0) + start_ms / 1000.0
                    seg["end"] = seg.get("end", 0.0) + start_ms / 1000.0
                segments.extend(chunk_segments)
            return segments

        transcripts: List[str] = []
        for idx, (chunk, _start_ms) in enumerate(self._chunk_audio(audio)):
            transcripts.append(self._transcribe_chunk(chunk, path.suffix, idx, diarizing=False))

        return "\n".join(part.strip() for part in transcripts if part.strip())

    def _chunk_audio(self, audio: AudioSegment) -> Iterable[Tuple[AudioSegment, int]]:
        """Yield (chunk, start_ms) pairs of approximately configured size."""

        if len(audio) <= self.chunk_duration_ms:
            yield audio, 0
            return

        total_chunks = math.ceil(len(audio) / self.chunk_duration_ms)
        for i in range(total_chunks):
            start_ms = i * self.chunk_duration_ms
            end_ms = min(len(audio), start_ms + self.chunk_duration_ms)
            yield audio[start_ms:end_ms], start_ms

    def _transcribe_chunk(self, chunk: AudioSegment, suffix: str, idx: int, diarizing: bool) -> Union[str, List[dict]]:
        """Send a single chunk to the Transcriptions API and return text or segments."""

        export_format = suffix.lstrip(".") or "wav"

        with tempfile.NamedTemporaryFile(suffix=f".{export_format}", delete=True) as tmp:
            # pydub relies on ffmpeg/avlib being available in PATH for export.
            chunk.export(tmp.name, format=export_format)
            tmp.flush()

            with open(tmp.name, "rb") as f:
                payload = {
                    "model": self.model,
                    "file": f,
                }

                if diarizing:
                    extra_body = None
                    if self.known_speaker_names:
                        extra_body = {
                            "known_speaker_names": self.known_speaker_names,
                            "known_speaker_references": self.known_speaker_references,
                        }

                    payload.update(
                        response_format="diarized_json",
                        chunking_strategy="auto",
                        extra_body=extra_body,
                    )
                else:
                    payload.update(
                        temperature=self.temperature,
                        language=self.language,
                        prompt=f"Chunk {idx + 1}: continuation of a longer recording.",
                    )

                response = self.client.audio.transcriptions.create(**payload)

        if diarizing:
            # Normalize Pydantic segment objects to plain dicts for easy downstream use.
            normed: List[dict] = []
            for seg in response.segments or []:
                normed.append(
                    {
                        "speaker": getattr(seg, "speaker", None),
                        "start": getattr(seg, "start", 0.0),
                        "end": getattr(seg, "end", 0.0),
                        "text": getattr(seg, "text", ""),
                    }
                )
            return normed
        return response.text

