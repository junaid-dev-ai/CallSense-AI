"""
Call Center Analytics Orchestrator
====================================
Ties together: Transcription → Diarization → Emotion → NLP

Usage:
    from src.orchestrator import AnalyticsPlatform

    platform = AnalyticsPlatform()
    result   = platform.process_audio("call_001.wav")
    print(result.analysis.to_dict())
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

log = logging.getLogger("orchestrator")


@dataclass
class ProcessingResult:
    call_id:              str
    audio_path:           str
    transcription:        object   # TranscriptionResult
    analysis:             object   # CallAnalysis
    processing_time_sec:  float
    backend_info:         dict

    def to_dict(self) -> dict:
        return {
            "call_id":             self.call_id,
            "audio_path":          self.audio_path,
            "processing_time_sec": self.processing_time_sec,
            "backend_info":        self.backend_info,
            "transcription": {
                "language":    self.transcription.language,
                "duration":    self.transcription.duration_seconds,
                "word_count":  self.transcription.word_count,
                "full_text":   self.transcription.full_text,
                "backend":     self.transcription.backend,
                "segments": [
                    {
                        "id":         s.id,
                        "start":      s.start,
                        "end":        s.end,
                        "text":       s.text,
                        "speaker":    s.speaker,
                        "emotion":    s.emotion,
                        "confidence": s.confidence,
                    }
                    for s in self.transcription.segments
                ],
            },
            "analysis": self.analysis.to_dict(),
        }

    def save_json(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        log.info("Saved result → %s", p)
        return p


class AnalyticsPlatform:
    """
    Production call-center analytics platform.

    Parameters
    ----------
    model_size : Whisper model to use ("tiny", "base", "small", "medium", "large-v3")
    force_mock : Skip real audio processing, use synthetic demo data
    hf_token   : HuggingFace token for pyannote diarization
    """

    def __init__(
        self,
        model_size: str = "base",
        force_mock: bool = False,
        hf_token: Optional[str] = None,
    ):
        self.model_size  = model_size
        self.force_mock  = force_mock
        self.hf_token    = hf_token

        log.info("Initialising AnalyticsPlatform (model=%s, mock=%s)", model_size, force_mock)

        from src.transcription.engine import TranscriptionEngine
        from src.diarization.engine import DiarizationEngine
        from src.emotion.engine import EmotionEngine
        from src.nlp.pipeline import NLPPipeline

        self.transcriber   = TranscriptionEngine(model_size=model_size, force_mock=force_mock)
        self.diarizer      = DiarizationEngine(force_mock=force_mock, hf_token=hf_token)
        self.emotion_engine = EmotionEngine()
        self.nlp           = NLPPipeline()

        log.info("Platform ready | transcription=%s | diarization=%s | emotion=%s",
                 self.transcriber.backend,
                 self.diarizer.backend,
                 self.emotion_engine.backend)

    def process_audio(
        self,
        audio_path: str,
        call_id: Optional[str] = None,
        language: Optional[str] = None,
        num_speakers: Optional[int] = None,
    ) -> ProcessingResult:
        """
        Full pipeline: audio → transcription → diarization → emotion → NLP analysis.
        """
        call_id = call_id or Path(audio_path).stem
        t0      = time.monotonic()
        log.info("Processing call '%s' from %s", call_id, audio_path)

        # 1. Transcribe
        log.info("[1/4] Transcribing…")
        transcription = self.transcriber.transcribe(audio_path, language=language)
        log.info("  → %d segments, %d words, lang=%s",
                 len(transcription.segments), transcription.word_count, transcription.language)

        # 2. Diarize (who spoke when)
        log.info("[2/4] Diarizing speakers…")
        diar_segs  = self.diarizer.diarize(audio_path, num_speakers=num_speakers)
        from src.diarization.engine import assign_speakers
        transcription.segments = assign_speakers(transcription.segments, diar_segs)
        n_speakers = len({s.speaker for s in transcription.segments if s.speaker})
        log.info("  → %d speakers detected", n_speakers)

        # 3. Emotion per segment
        log.info("[3/4] Detecting emotions…")
        for seg in transcription.segments:
            result = self.emotion_engine.detect(seg.text)
            seg.emotion = result.primary_emotion

        # 4. NLP analysis
        log.info("[4/4] Running NLP pipeline…")
        analysis = self.nlp.analyse_call(
            call_id=call_id,
            segments=transcription.segments,
            full_text=transcription.full_text,
            duration_seconds=transcription.duration_seconds,
        )

        elapsed = time.monotonic() - t0
        log.info("Call '%s' processed in %.2fs", call_id, elapsed)

        return ProcessingResult(
            call_id=call_id,
            audio_path=str(audio_path),
            transcription=transcription,
            analysis=analysis,
            processing_time_sec=round(elapsed, 3),
            backend_info={
                "transcription": self.transcriber.backend,
                "diarization":   self.diarizer.backend,
                "emotion":       self.emotion_engine.backend,
            },
        )

    def process_batch(
        self,
        audio_paths: list[str],
        output_dir: Optional[str] = None,
    ) -> list[ProcessingResult]:
        """Process multiple audio files and optionally save JSON results."""
        results = []
        for i, path in enumerate(audio_paths, 1):
            log.info("Batch: processing %d/%d – %s", i, len(audio_paths), path)
            result = self.process_audio(path)
            if output_dir:
                out = Path(output_dir) / f"{result.call_id}_analysis.json"
                result.save_json(out)
            results.append(result)
        log.info("Batch complete: %d calls processed", len(results))
        return results
