"""
Speaker Diarization
====================
Identifies WHO spoke WHEN in an audio recording.

Backends (in priority order):
  1. pyannote.audio 3.x  – state-of-the-art neural diarization
     Requires: pip install pyannote.audio
     Requires: HuggingFace token with access to pyannote/speaker-diarization-3.1

  2. Energy-based heuristic – no model download, deterministic
     Splits audio into windows, clusters by RMS energy profile.
     Works well for 2-speaker calls with clear turn-taking.

  3. Mock diarizer – for CI / demo

Output: list of DiarizationSegment → merged into TranscriptionResult.segments
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import numpy as np

log = logging.getLogger("diarization")

try:
    from pyannote.audio import Pipeline as PyannotePipeline
    _PYANNOTE = True
except ImportError:
    _PYANNOTE = False
    log.info("pyannote.audio not installed – using energy-based diarization")

try:
    import librosa
    _LIBROSA = True
except ImportError:
    _LIBROSA = False


@dataclass
class DiarizationSegment:
    start: float
    end: float
    speaker: str   # e.g. "SPEAKER_00"

    @property
    def duration(self) -> float:
        return self.end - self.start


# ─── Pyannote backend ────────────────────────────────────────────────────────

class PyannoteDiarizer:
    """Neural diarization via pyannote.audio 3.x."""

    def __init__(self, hf_token: Optional[str] = None):
        self.hf_token = hf_token or os.getenv("HF_TOKEN", "")
        self._pipeline = None

    def _load(self):
        if self._pipeline is None:
            log.info("Loading pyannote speaker-diarization-3.1…")
            self._pipeline = PyannotePipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=self.hf_token,
            )

    def diarize(self, audio_path: str,
                num_speakers: Optional[int] = None) -> list[DiarizationSegment]:
        self._load()
        kwargs = {"num_speakers": num_speakers} if num_speakers else {}
        diarization = self._pipeline(audio_path, **kwargs)

        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append(DiarizationSegment(
                start=round(turn.start, 3),
                end=round(turn.end, 3),
                speaker=speaker,
            ))
        log.info("Pyannote diarized %d segments, %d speakers",
                 len(segments), len({s.speaker for s in segments}))
        return segments


# ─── Energy-based heuristic diarizer ─────────────────────────────────────────

def _rms_energy(signal: np.ndarray, hop_len: int) -> np.ndarray:
    """Compute frame-level RMS energy."""
    frames = []
    for i in range(0, len(signal) - hop_len, hop_len):
        chunk = signal[i : i + hop_len]
        frames.append(float(np.sqrt(np.mean(chunk ** 2))))
    return np.array(frames)


def _kmeans_1d(values: np.ndarray, k: int = 2, iters: int = 30) -> np.ndarray:
    """Simple 1-D k-means for energy-based speaker clustering."""
    idx = np.argsort(values)
    centroids = values[idx[:: len(idx) // k]][:k].copy()
    labels    = np.zeros(len(values), dtype=int)
    for _ in range(iters):
        dists  = np.abs(values[:, None] - centroids[None, :])
        labels = dists.argmin(axis=1)
        for c in range(k):
            mask = labels == c
            if mask.any():
                centroids[c] = values[mask].mean()
    return labels


class EnergyBasedDiarizer:
    """
    Lightweight energy-based speaker diarizer.
    Assumes 2 speakers with differing energy profiles (typical for call centers:
    agent headset vs customer phone line).
    """

    def __init__(self, window_sec: float = 1.0, hop_sec: float = 0.5,
                 num_speakers: int = 2, sr: int = 16000):
        self.window_sec   = window_sec
        self.hop_sec      = hop_sec
        self.num_speakers = num_speakers
        self.sr           = sr

    def diarize(self, audio_path: str,
                num_speakers: Optional[int] = None) -> list[DiarizationSegment]:
        n_spk = num_speakers or self.num_speakers

        if _LIBROSA:
            signal, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        else:
            log.warning("librosa not installed – generating synthetic diarization")
            return self._synthetic_diarize(audio_path)

        hop_len  = int(self.hop_sec * sr)
        energy   = _rms_energy(signal, hop_len)
        labels   = _kmeans_1d(energy, k=n_spk)

        segments: list[DiarizationSegment] = []
        current_label = labels[0]
        start_frame   = 0

        for i, lbl in enumerate(labels[1:], 1):
            if lbl != current_label:
                t_start = start_frame * self.hop_sec
                t_end   = i * self.hop_sec
                if t_end - t_start > 0.2:  # min segment length
                    segments.append(DiarizationSegment(
                        start=round(t_start, 3),
                        end=round(t_end, 3),
                        speaker=f"SPEAKER_{current_label:02d}",
                    ))
                start_frame   = i
                current_label = lbl

        # Last segment
        t_start = start_frame * self.hop_sec
        t_end   = len(energy) * self.hop_sec
        if t_end - t_start > 0.2:
            segments.append(DiarizationSegment(
                start=round(t_start, 3),
                end=round(t_end, 3),
                speaker=f"SPEAKER_{current_label:02d}",
            ))

        log.info("Energy diarizer: %d segments", len(segments))
        return segments

    def _synthetic_diarize(self, audio_path: str) -> list[DiarizationSegment]:
        """Fallback: generate plausible turn-taking pattern."""
        from src.transcription.engine import MOCK_SEGMENTS_DATA
        return [
            DiarizationSegment(start=s, end=e, speaker=spk)
            for s, e, _, spk in MOCK_SEGMENTS_DATA
        ]


# ─── Mock diarizer ────────────────────────────────────────────────────────────

class MockDiarizer:
    def diarize(self, audio_path: str,
                num_speakers: Optional[int] = None) -> list[DiarizationSegment]:
        from src.transcription.engine import MOCK_SEGMENTS_DATA
        return [
            DiarizationSegment(start=s, end=e, speaker=spk)
            for s, e, _, spk in MOCK_SEGMENTS_DATA
        ]


# ─── Merge diarization into transcription segments ───────────────────────────

def assign_speakers(
    transcription_segments: list,   # list[Segment]
    diarization: list[DiarizationSegment],
    overlap_threshold: float = 0.3,
) -> list:
    """
    Assigns speaker labels to transcription segments using
    maximum-overlap matching.
    """
    for seg in transcription_segments:
        best_speaker  = None
        best_overlap  = 0.0

        for diar in diarization:
            overlap_start = max(seg.start, diar.start)
            overlap_end   = min(seg.end,   diar.end)
            overlap       = max(0.0, overlap_end - overlap_start)

            if overlap > best_overlap:
                best_overlap  = overlap
                best_speaker  = diar.speaker

        if best_speaker and best_overlap >= overlap_threshold:
            seg.speaker = best_speaker
        elif best_speaker:
            seg.speaker = best_speaker  # assign even if low overlap

    return transcription_segments


# ─── Public factory ───────────────────────────────────────────────────────────

class DiarizationEngine:
    """Unified diarization interface."""

    def __init__(self, force_mock: bool = False, hf_token: Optional[str] = None):
        self.force_mock = force_mock
        self.hf_token   = hf_token or os.getenv("HF_TOKEN", "")
        self._backend   = self._init_backend()

    def _init_backend(self) -> str:
        if self.force_mock:
            self._d = MockDiarizer()
            return "mock"
        if _PYANNOTE and self.hf_token:
            self._d = PyannoteDiarizer(self.hf_token)
            return "pyannote"
        if _LIBROSA:
            self._d = EnergyBasedDiarizer()
            return "energy"
        self._d = MockDiarizer()
        return "mock"

    def diarize(self, audio_path: str,
                num_speakers: Optional[int] = None) -> list[DiarizationSegment]:
        return self._d.diarize(audio_path, num_speakers=num_speakers)

    @property
    def backend(self) -> str:
        return self._backend
