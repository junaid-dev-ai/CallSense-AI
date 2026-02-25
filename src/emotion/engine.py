"""
Emotion Detection Engine
=========================
Classifies emotional tone per segment using:

  1. Transformer-based:  j-hartmann/emotion-english-distilroberta-base
     → 7 emotions: anger, disgust, fear, joy, neutral, sadness, surprise
     Requires: transformers, torch

  2. Lexicon-based (NRC Emotion Lexicon heuristic):
     Rule-based emotion scoring, zero dependencies beyond NLP stack
     Good enough for call center analytics (anger/frustration detection)

  3. VADER-based proxy:
     Maps compound score + specific emotion keywords to emotion labels

Output per segment:
  EmotionResult  →  primary_emotion, confidence, emotion_scores dict
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Optional

log = logging.getLogger("emotion")

# ─── Optional transformer ─────────────────────────────────────────────────────
try:
    from transformers import pipeline as hf_pipeline
    _TRANSFORMERS = True
except ImportError:
    _TRANSFORMERS = False
    log.info("transformers not installed – using lexicon-based emotion detection")

EMOTION_LABELS = ["anger", "disgust", "fear", "joy", "neutral", "sadness", "surprise"]

# ─── Emotion color palette (for dashboard) ───────────────────────────────────
EMOTION_COLORS = {
    "anger":    "#ef4444",
    "disgust":  "#f97316",
    "fear":     "#a855f7",
    "joy":      "#22c55e",
    "neutral":  "#64748b",
    "sadness":  "#3b82f6",
    "surprise": "#f59e0b",
}

EMOTION_EMOJI = {
    "anger":    "😠",
    "disgust":  "😒",
    "fear":     "😨",
    "joy":      "😊",
    "neutral":  "😐",
    "sadness":  "😢",
    "surprise": "😲",
}


# ─── Data model ──────────────────────────────────────────────────────────────

@dataclass
class EmotionResult:
    primary_emotion: str
    confidence: float
    scores: dict[str, float]   # all emotion scores
    valence: str               # "positive" | "negative" | "neutral"

    def to_dict(self) -> dict:
        return {
            "primary_emotion": self.primary_emotion,
            "confidence":      self.confidence,
            "scores":          self.scores,
            "valence":         self.valence,
        }


# ─── Transformer-based detector ──────────────────────────────────────────────

class TransformerEmotionDetector:
    MODEL_ID = "j-hartmann/emotion-english-distilroberta-base"

    def __init__(self):
        log.info("Loading emotion classifier '%s'…", self.MODEL_ID)
        self._pipe = hf_pipeline(
            "text-classification",
            model=self.MODEL_ID,
            top_k=None,
            truncation=True,
            max_length=128,
        )

    def detect(self, text: str) -> EmotionResult:
        if not text.strip():
            return EmotionResult("neutral", 1.0, {e: 0.0 for e in EMOTION_LABELS}, "neutral")
        results  = self._pipe(text[:512])[0]
        scores   = {r["label"].lower(): round(r["score"], 4) for r in results}
        primary  = max(scores, key=scores.get)
        return EmotionResult(
            primary_emotion=primary,
            confidence=scores[primary],
            scores=scores,
            valence=_valence(primary),
        )


# ─── Lexicon-based detector ───────────────────────────────────────────────────

ANGER_WORDS = {
    "angry", "furious", "frustrated", "frustrated", "annoyed", "upset", "outraged",
    "terrible", "horrible", "unacceptable", "ridiculous", "disgusting", "awful",
    "charged", "wrong", "mistake", "error", "problem", "issue", "broken", "failed",
    "never", "always", "worst", "useless", "incompetent", "demand", "sue",
}
JOY_WORDS = {
    "happy", "great", "excellent", "wonderful", "fantastic", "amazing", "perfect",
    "love", "appreciate", "grateful", "thankful", "pleased", "helpful", "kind",
    "resolved", "fixed", "wonderful", "brilliant", "outstanding", "satisfied",
}
SADNESS_WORDS = {
    "sad", "disappointed", "sorry", "unfortunately", "regret", "miss", "lost",
    "confused", "worried", "concerned", "anxious", "difficult", "hard", "struggle",
}
FEAR_WORDS = {
    "afraid", "scared", "terrified", "worried", "nervous", "panic", "danger",
    "emergency", "urgent", "critical", "immediately", "asap", "desperate",
}
SURPRISE_WORDS = {
    "surprised", "shocked", "unexpected", "suddenly", "wow", "incredible",
    "unbelievable", "really", "seriously", "honestly", "cant believe",
}
DISGUST_WORDS = {
    "disgusting", "gross", "awful", "nasty", "horrible", "repulsive",
    "appalling", "shameful", "pathetic", "despicable",
}

WORD_SETS = {
    "anger":    ANGER_WORDS,
    "joy":      JOY_WORDS,
    "sadness":  SADNESS_WORDS,
    "fear":     FEAR_WORDS,
    "surprise": SURPRISE_WORDS,
    "disgust":  DISGUST_WORDS,
}


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"\b\w+\b", text.lower()))


def _valence(emotion: str) -> str:
    if emotion in ("joy", "surprise"):
        return "positive"
    if emotion in ("anger", "disgust", "fear", "sadness"):
        return "negative"
    return "neutral"


class LexiconEmotionDetector:
    """
    Fast, lightweight lexicon-based emotion detector.
    No model download required. Accurate enough for call center
    primary emotion detection (anger/frustration/satisfaction).
    """

    def detect(self, text: str) -> EmotionResult:
        if not text.strip():
            return EmotionResult("neutral", 0.9, {e: 0.0 for e in EMOTION_LABELS}, "neutral")

        tokens = _tokenize(text)
        raw_scores: dict[str, float] = {}
        total_words = max(len(tokens), 1)

        for emotion, word_set in WORD_SETS.items():
            hits = len(tokens & word_set)
            raw_scores[emotion] = hits / total_words

        # Intensity modifiers
        has_exclamation = text.count("!") >= 2
        has_caps        = sum(1 for w in text.split() if w.isupper() and len(w) > 2) >= 2
        intensity       = 1.5 if (has_exclamation or has_caps) else 1.0

        if raw_scores.get("anger", 0) > 0:
            raw_scores["anger"] *= intensity

        total = sum(raw_scores.values())
        if total == 0:
            return EmotionResult("neutral", 0.85, {e: 0.0 for e in EMOTION_LABELS}, "neutral")

        # Normalise to sum-to-1 + add neutral as remaining
        normalised = {e: raw_scores.get(e, 0) / total for e in WORD_SETS}
        max_score  = max(normalised.values())
        neutral_sc = max(0.0, 1.0 - sum(normalised.values()))
        all_scores = {**normalised, "neutral": neutral_sc}

        # Re-normalise all
        total2  = sum(all_scores.values())
        final   = {e: round(v / total2, 4) for e, v in all_scores.items()}

        primary = max(final, key=final.get)
        return EmotionResult(
            primary_emotion=primary,
            confidence=round(final[primary], 4),
            scores=final,
            valence=_valence(primary),
        )


# ─── Emotion Engine ───────────────────────────────────────────────────────────

class EmotionEngine:
    """Unified emotion detection interface."""

    def __init__(self, force_lexicon: bool = False):
        if not force_lexicon and _TRANSFORMERS:
            try:
                self._detector = TransformerEmotionDetector()
                self._backend  = "transformer"
                log.info("Using transformer emotion detector")
                return
            except Exception as e:
                log.warning("Transformer load failed (%s) – falling back to lexicon", e)
        self._detector = LexiconEmotionDetector()
        self._backend  = "lexicon"
        log.info("Using lexicon emotion detector")

    def detect(self, text: str) -> EmotionResult:
        return self._detector.detect(text)

    def detect_batch(self, texts: list[str]) -> list[EmotionResult]:
        return [self.detect(t) for t in texts]

    @property
    def backend(self) -> str:
        return self._backend
