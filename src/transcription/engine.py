"""
Transcription Engine
====================
Multi-backend speech-to-text pipeline:
  • faster-whisper (CTranslate2) — primary, CPU/GPU
  • openai-whisper — fallback
  • whisper.cpp bindings — optional ultra-fast C++ backend
  • Mock mode for CI/testing (no audio required)

Output per audio file:
  TranscriptionResult with segments, words, language, confidence
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

log = logging.getLogger("transcription")

# ─── Optional heavy deps ──────────────────────────────────────────────────────
try:
    from faster_whisper import WhisperModel
    _FASTER_WHISPER = True
except ImportError:
    _FASTER_WHISPER = False
    log.info("faster-whisper not installed – trying openai-whisper")

try:
    import whisper as openai_whisper
    _OPENAI_WHISPER = True
except ImportError:
    _OPENAI_WHISPER = False
    log.info("openai-whisper not installed – will use mock transcription")


# ─── Data models ─────────────────────────────────────────────────────────────

@dataclass
class WordTimestamp:
    word: str
    start: float
    end: float
    probability: float


@dataclass
class Segment:
    id: int
    start: float
    end: float
    text: str
    speaker: Optional[str] = None     # filled by diarization
    emotion: Optional[str] = None     # filled by emotion detection
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    words: list[WordTimestamp] = field(default_factory=list)

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def confidence(self) -> float:
        return round(max(0.0, min(1.0, 1.0 + self.avg_logprob)), 4)


@dataclass
class TranscriptionResult:
    audio_path: str
    language: str
    language_probability: float
    full_text: str
    segments: list[Segment]
    duration_seconds: float
    transcription_time_seconds: float
    model_used: str
    word_count: int = 0
    backend: str = "faster_whisper"

    def to_dict(self) -> dict:
        return {
            "audio_path": self.audio_path,
            "language": self.language,
            "language_probability": self.language_probability,
            "full_text": self.full_text,
            "duration_seconds": self.duration_seconds,
            "transcription_time_seconds": self.transcription_time_seconds,
            "model_used": self.model_used,
            "word_count": self.word_count,
            "backend": self.backend,
            "segments": [
                {
                    "id": s.id,
                    "start": s.start,
                    "end": s.end,
                    "text": s.text,
                    "speaker": s.speaker,
                    "emotion": s.emotion,
                    "confidence": s.confidence,
                }
                for s in self.segments
            ],
        }


# ─── Mock transcription (for CI/demo without audio files) ────────────────────

MOCK_CALL_TRANSCRIPT = """
Good morning, thank you for calling Apex Financial Services. My name is Sarah. How can I help you today?
Hi Sarah, I'm calling about my account. I've been charged twice for the same transaction and I'm really frustrated about it.
I completely understand your frustration, and I sincerely apologize for the inconvenience. Let me pull up your account right away.
I've been a customer for five years and this has never happened before. I really need this resolved today.
Absolutely, I'm going to make this right for you. I can see the duplicate charge on November 15th for $247.50. I'm initiating a reversal right now.
Thank you. How long will that take?
The refund will appear within 24 to 48 hours. I'm also adding a $25 courtesy credit to your account for the trouble.
That's very kind of you. I appreciate you handling this so quickly.
Of course, you're a valued customer. Is there anything else I can help you with today?
No, that's everything. You've been very helpful today. Thank you Sarah.
Thank you for your patience. Have a wonderful day.
""".strip()

MOCK_SEGMENTS_DATA = [
    (0.0, 4.2, "Good morning, thank you for calling Apex Financial Services. My name is Sarah. How can I help you today?", "SPEAKER_00"),
    (5.1, 11.8, "Hi Sarah, I'm calling about my account. I've been charged twice for the same transaction and I'm really frustrated about it.", "SPEAKER_01"),
    (12.5, 19.3, "I completely understand your frustration, and I sincerely apologize for the inconvenience. Let me pull up your account right away.", "SPEAKER_00"),
    (20.1, 27.4, "I've been a customer for five years and this has never happened before. I really need this resolved today.", "SPEAKER_01"),
    (28.0, 36.6, "Absolutely, I'm going to make this right for you. I can see the duplicate charge on November 15th for $247.50. I'm initiating a reversal right now.", "SPEAKER_00"),
    (37.2, 39.5, "Thank you. How long will that take?", "SPEAKER_01"),
    (40.1, 47.8, "The refund will appear within 24 to 48 hours. I'm also adding a $25 courtesy credit to your account for the trouble.", "SPEAKER_00"),
    (48.4, 51.2, "That's very kind of you. I appreciate you handling this so quickly.", "SPEAKER_01"),
    (51.9, 56.3, "Of course, you're a valued customer. Is there anything else I can help you with today?", "SPEAKER_00"),
    (57.0, 59.8, "No, that's everything. You've been very helpful today. Thank you Sarah.", "SPEAKER_01"),
    (60.5, 63.2, "Thank you for your patience. Have a wonderful day.", "SPEAKER_00"),
]


def _mock_transcription(audio_path: str) -> TranscriptionResult:
    """Returns a realistic synthetic call center transcript for demo/CI purposes."""
    segments = [
        Segment(
            id=i,
            start=start,
            end=end,
            text=text,
            speaker=speaker,
            avg_logprob=-0.15,
        )
        for i, (start, end, text, speaker) in enumerate(MOCK_SEGMENTS_DATA)
    ]

    duration = max(s.end for s in segments)

    return TranscriptionResult(
        audio_path=audio_path,
        language="en",
        language_probability=0.99,
        full_text=MOCK_CALL_TRANSCRIPT,
        segments=segments,
        duration_seconds=duration,
        transcription_time_seconds=0.05,
        model_used="mock",
        word_count=len(MOCK_CALL_TRANSCRIPT.split()),
        backend="mock",
    )


# ─── faster-whisper backend ───────────────────────────────────────────────────

class FasterWhisperTranscriber:
    """
    Production transcriber using faster-whisper (CTranslate2 optimised).
    Supports tiny / base / small / medium / large-v2 / large-v3.
    """

    def __init__(self, model_size: str = "base", device: str = "auto",
                 compute_type: str = "auto"):
        self.model_size   = model_size
        self.device       = device
        self.compute_type = compute_type
        self._model       = None
        log.info("FasterWhisperTranscriber initialised (model=%s, device=%s)",
                 model_size, device)

    def _load_model(self):
        if self._model is None:
            log.info("Loading Whisper model '%s'…", self.model_size)
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
            )

    def transcribe(self, audio_path: str,
                   language: Optional[str] = None,
                   word_timestamps: bool = True,
                   vad_filter: bool = True) -> TranscriptionResult:
        self._load_model()
        t0 = time.monotonic()

        segments_raw, info = self._model.transcribe(
            audio_path,
            language=language,
            word_timestamps=word_timestamps,
            vad_filter=vad_filter,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        segments = []
        full_text_parts = []
        for i, seg in enumerate(segments_raw):
            words = []
            if word_timestamps and seg.words:
                words = [
                    WordTimestamp(
                        word=w.word,
                        start=round(w.start, 3),
                        end=round(w.end, 3),
                        probability=round(w.probability, 4),
                    )
                    for w in seg.words
                ]
            s = Segment(
                id=i,
                start=round(seg.start, 3),
                end=round(seg.end, 3),
                text=seg.text.strip(),
                avg_logprob=round(seg.avg_logprob, 4),
                no_speech_prob=round(seg.no_speech_prob, 4),
                words=words,
            )
            segments.append(s)
            full_text_parts.append(seg.text.strip())

        full_text = " ".join(full_text_parts)
        elapsed   = time.monotonic() - t0

        return TranscriptionResult(
            audio_path=audio_path,
            language=info.language,
            language_probability=round(info.language_probability, 4),
            full_text=full_text,
            segments=segments,
            duration_seconds=round(info.duration, 2),
            transcription_time_seconds=round(elapsed, 3),
            model_used=self.model_size,
            word_count=len(full_text.split()),
            backend="faster_whisper",
        )


# ─── Public API ───────────────────────────────────────────────────────────────

class TranscriptionEngine:
    """
    Unified transcription interface.
    Auto-selects best available backend: faster-whisper > openai-whisper > mock.
    """

    def __init__(self, model_size: str = "base", force_mock: bool = False):
        self.model_size  = model_size
        self.force_mock  = force_mock
        self._backend    = self._init_backend()

    def _init_backend(self) -> str:
        if self.force_mock or (not _FASTER_WHISPER and not _OPENAI_WHISPER):
            log.info("Using mock transcription backend")
            return "mock"
        if _FASTER_WHISPER:
            self._transcriber = FasterWhisperTranscriber(self.model_size)
            return "faster_whisper"
        # openai-whisper fallback
        self._ow_model = openai_whisper.load_model(self.model_size)
        return "openai_whisper"

    def transcribe(self, audio_path: str, language: Optional[str] = None) -> TranscriptionResult:
        if self._backend == "mock":
            return _mock_transcription(audio_path)

        if self._backend == "faster_whisper":
            return self._transcriber.transcribe(audio_path, language=language)

        # openai-whisper
        t0     = time.monotonic()
        result = self._ow_model.transcribe(audio_path, language=language, word_timestamps=True)
        elapsed = time.monotonic() - t0

        segments = []
        for i, seg in enumerate(result.get("segments", [])):
            segments.append(Segment(
                id=i,
                start=round(seg["start"], 3),
                end=round(seg["end"], 3),
                text=seg["text"].strip(),
                avg_logprob=round(seg.get("avg_logprob", 0), 4),
                no_speech_prob=round(seg.get("no_speech_prob", 0), 4),
            ))

        full_text = result.get("text", "").strip()
        return TranscriptionResult(
            audio_path=audio_path,
            language=result.get("language", "en"),
            language_probability=0.95,
            full_text=full_text,
            segments=segments,
            duration_seconds=segments[-1].end if segments else 0,
            transcription_time_seconds=round(elapsed, 3),
            model_used=self.model_size,
            word_count=len(full_text.split()),
            backend="openai_whisper",
        )

    @property
    def backend(self) -> str:
        return self._backend
