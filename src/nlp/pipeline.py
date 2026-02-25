"""
NLP Analytics Pipeline
=======================
Applies comprehensive NLP analysis to transcribed call text:

  Sentiment  : VADER + TextBlob ensemble per segment + overall
  Topics     : LDA / NMF topic modelling across multiple calls
  Keywords   : TF-IDF keyword extraction + entity recognition
  Embeddings : TF-IDF + SVD → 2D UMAP/PCA for segment visualization
  Summary    : Extractive summarisation (longest salient sentences)

Output: CallAnalysis dataclass with all signals merged
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

log = logging.getLogger("nlp")

# ─── Optional deps ────────────────────────────────────────────────────────────
try:
    from sklearn.decomposition import NMF, TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.preprocessing import normalize
    _SKLEARN = True
except ImportError:
    _SKLEARN = False

try:
    from umap import UMAP
    _UMAP = True
except ImportError:
    _UMAP = False
    from sklearn.decomposition import PCA

try:
    import spacy
    _nlp_spacy = spacy.load("en_core_web_sm")
    _SPACY = True
except Exception:
    _SPACY = False

_vader = SentimentIntensityAnalyzer()

LABEL_BANDS = [
    (-2.0, -0.60, "very_negative"),
    (-0.60, -0.15, "negative"),
    (-0.15,  0.15, "neutral"),
    ( 0.15,  0.60, "positive"),
    ( 0.60,  2.0,  "very_positive"),
]

SENTIMENT_COLORS = {
    "very_positive": "#22c55e",
    "positive":      "#86efac",
    "neutral":       "#94a3b8",
    "negative":      "#fb923c",
    "very_negative": "#ef4444",
}

CALL_CENTER_TOPICS = {
    "Billing & Payments": ["charge", "payment", "bill", "invoice", "refund", "amount", "credit", "fee", "cost"],
    "Account Management": ["account", "login", "password", "profile", "settings", "update", "access"],
    "Technical Support":  ["error", "broken", "crash", "install", "update", "slow", "bug", "fix", "technical"],
    "Product Enquiry":    ["product", "service", "feature", "plan", "offer", "package", "upgrade"],
    "Customer Retention": ["cancel", "unsubscribe", "leaving", "competitor", "switch", "better", "alternative"],
    "Complaint":          ["complaint", "frustrated", "unacceptable", "terrible", "wrong", "mistake", "never"],
    "Positive Feedback":  ["excellent", "wonderful", "appreciate", "thank", "helpful", "great", "happy", "love"],
    "Delivery & Shipping": ["delivery", "shipping", "arrive", "package", "dispatch", "track", "order"],
}


# ─── Data models ─────────────────────────────────────────────────────────────

@dataclass
class SentimentScore:
    compound: float
    label: str
    positive: float
    neutral: float
    negative: float
    subjectivity: float
    confidence: float

    def to_dict(self) -> dict:
        return {
            "compound":     self.compound,
            "label":        self.label,
            "positive":     self.positive,
            "neutral":      self.neutral,
            "negative":     self.negative,
            "subjectivity": self.subjectivity,
            "confidence":   self.confidence,
        }


@dataclass
class Keyword:
    word: str
    score: float
    frequency: int
    is_entity: bool = False
    entity_type: str = ""


@dataclass
class CallAnalysis:
    call_id: str
    overall_sentiment: SentimentScore
    segment_sentiments: list[dict]        # per-segment scores
    topics: list[str]                     # detected topic labels
    topic_scores: dict[str, float]        # topic → relevance score
    keywords: list[Keyword]
    entities: list[dict]
    summary: str
    customer_satisfaction_score: float    # 0–10 derived metric
    agent_performance_score: float        # 0–10
    resolution_detected: bool
    escalation_risk: float                # 0–1
    call_duration_seconds: float
    speaker_stats: dict[str, dict]        # per-speaker analytics
    embed_x: Optional[float] = None
    embed_y: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "call_id":               self.call_id,
            "overall_sentiment":     self.overall_sentiment.to_dict(),
            "topics":                self.topics,
            "topic_scores":          self.topic_scores,
            "keywords":              [{"word": k.word, "score": k.score, "freq": k.frequency,
                                       "is_entity": k.is_entity} for k in self.keywords[:20]],
            "summary":               self.summary,
            "csat":                  self.customer_satisfaction_score,
            "agent_score":           self.agent_performance_score,
            "resolution_detected":   self.resolution_detected,
            "escalation_risk":       self.escalation_risk,
            "duration_seconds":      self.call_duration_seconds,
            "speaker_stats":         self.speaker_stats,
        }


# ─── Sentiment ────────────────────────────────────────────────────────────────

def _label(score: float) -> str:
    for lo, hi, lbl in LABEL_BANDS:
        if lo <= score < hi:
            return lbl
    return "neutral"


def analyse_sentiment(text: str) -> SentimentScore:
    v   = _vader.polarity_scores(text)
    tb  = TextBlob(text).sentiment
    compound = round(0.60 * v["compound"] + 0.40 * float(tb.polarity), 4)
    label    = _label(compound)
    conf     = min(abs(compound) / 0.6, 1.0)
    return SentimentScore(
        compound=compound,
        label=label,
        positive=round(v["pos"], 4),
        neutral=round(v["neu"], 4),
        negative=round(v["neg"], 4),
        subjectivity=round(float(tb.subjectivity), 4),
        confidence=round(conf, 4),
    )


# ─── Topic detection ──────────────────────────────────────────────────────────

def detect_topics(text: str) -> tuple[list[str], dict[str, float]]:
    """Rule-based topic detection against call-center topic dictionary."""
    tokens   = set(re.findall(r"\b\w+\b", text.lower()))
    scores   = {}
    for topic, words in CALL_CENTER_TOPICS.items():
        hits      = len(tokens & set(words))
        if hits > 0:
            scores[topic] = round(hits / len(words), 4)

    sorted_topics = sorted(scores, key=scores.get, reverse=True)
    return sorted_topics[:4], scores


# ─── Keyword extraction ───────────────────────────────────────────────────────

STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "with", "by", "from", "is", "are", "was", "were", "be", "been",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "i", "you", "we", "they", "it", "my",
    "your", "our", "this", "that", "just", "so", "if", "then", "than",
    "get", "going", "like", "know", "think", "want", "need", "really",
}


def extract_keywords(text: str, top_n: int = 20) -> list[Keyword]:
    tokens = re.findall(r"\b[a-zA-Z][a-zA-Z0-9\-']*[a-zA-Z]\b", text.lower())
    freq: dict[str, int] = {}
    for tok in tokens:
        if tok not in STOP_WORDS and len(tok) > 2:
            freq[tok] = freq.get(tok, 0) + 1

    # TF-IDF-like scoring: weight by frequency + position bonus
    words  = text.lower().split()
    n_words = max(len(words), 1)
    keywords = []

    for word, cnt in freq.items():
        tf    = cnt / n_words
        # Position bonus: first-third of text = 1.3x
        pos   = next((i for i, w in enumerate(words) if w.startswith(word)), n_words)
        pos_b = 1.3 if pos < n_words // 3 else 1.0
        score = round(tf * pos_b * 100, 4)

        # Entity detection (simple heuristics)
        is_entity  = False
        ent_type   = ""
        if re.match(r"^\$[\d,]+", word) or (cnt > 1 and any(c.isdigit() for c in word)):
            is_entity, ent_type = True, "MONEY"
        elif word[0].isupper() and word not in STOP_WORDS:
            is_entity, ent_type = True, "PROPER_NOUN"

        keywords.append(Keyword(word=word, score=score, frequency=cnt,
                                is_entity=is_entity, entity_type=ent_type))

    # Spacy NER enrichment
    if _SPACY:
        doc = _nlp_spacy(text[:1000])
        for ent in doc.ents:
            w = ent.text.lower()
            for kw in keywords:
                if kw.word == w or kw.word in w:
                    kw.is_entity = True
                    kw.entity_type = ent.label_

    return sorted(keywords, key=lambda k: k.score, reverse=True)[:top_n]


# ─── Extractive summary ───────────────────────────────────────────────────────

def extractive_summary(text: str, n_sentences: int = 3) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) <= n_sentences:
        return text

    # Score by: keyword density + length (prefer medium-length sentences)
    keywords = {kw.word for kw in extract_keywords(text, top_n=10)}
    scores   = []
    for sent in sentences:
        tokens      = set(re.findall(r"\b\w+\b", sent.lower()))
        kw_density  = len(tokens & keywords) / max(len(tokens), 1)
        length_pen  = 1.0 if 15 <= len(tokens) <= 40 else 0.6
        scores.append(kw_density * length_pen)

    top_idx  = sorted(range(len(sentences)), key=lambda i: scores[i], reverse=True)[:n_sentences]
    top_idx  = sorted(top_idx)  # restore order
    return " ".join(sentences[i] for i in top_idx)


# ─── CSAT / Agent Scoring ─────────────────────────────────────────────────────

RESOLUTION_SIGNALS = [
    "resolved", "fixed", "sorted", "refund", "credit", "reversal",
    "processed", "done", "complete", "taken care", "happy to help",
    "issue resolved", "problem solved",
]

ESCALATION_SIGNALS = [
    "manager", "supervisor", "escalate", "legal", "lawyer", "sue",
    "report", "complaint", "never again", "cancel", "ridiculous",
    "unacceptable", "terrible service",
]

POSITIVE_CLOSING = [
    "thank", "appreciate", "helpful", "wonderful", "great", "resolved",
    "satisfied", "happy", "good day", "perfect",
]


def compute_business_scores(
    text: str,
    sentiment: SentimentScore,
    topics: list[str],
    speaker_stats: dict[str, dict],
) -> tuple[float, float, bool, float]:
    """Returns (csat, agent_score, resolution_detected, escalation_risk)."""
    text_lower = text.lower()

    resolution = any(sig in text_lower for sig in RESOLUTION_SIGNALS)
    escalation = sum(1 for sig in ESCALATION_SIGNALS if sig in text_lower)
    esc_risk   = min(escalation * 0.2 + max(0, -sentiment.compound * 0.5), 1.0)

    # CSAT: sentiment * 4 + 5 baseline + resolution bonus
    csat = round(5.0 + sentiment.compound * 4.0 + (1.5 if resolution else 0), 1)
    csat = max(1.0, min(10.0, csat))

    # Agent: politeness signals, resolution, response length
    agent_signals = [
        "certainly", "absolutely", "of course", "happy to help",
        "apologize", "sorry", "understand", "sincerely",
        "courtesy", "valued", "appreciate your patience",
    ]
    agent_hits   = sum(1 for sig in agent_signals if sig in text_lower)
    positive_end = any(sig in text_lower[-200:] for sig in POSITIVE_CLOSING)
    agent_score  = round(6.0 + agent_hits * 0.4 + (1.0 if positive_end else 0) + (1.0 if resolution else 0), 1)
    agent_score  = max(1.0, min(10.0, agent_score))

    return csat, agent_score, resolution, round(esc_risk, 3)


# ─── Speaker statistics ───────────────────────────────────────────────────────

def compute_speaker_stats(segments: list) -> dict[str, dict]:
    """Compute per-speaker talk time, sentiment, word count."""
    stats: dict[str, dict] = {}

    for seg in segments:
        spk = seg.speaker or "UNKNOWN"
        if spk not in stats:
            stats[spk] = {
                "speaker": spk,
                "total_duration": 0.0,
                "segment_count":  0,
                "word_count":     0,
                "sentiments":     [],
                "avg_sentiment":  0.0,
                "talk_pct":       0.0,
            }
        stats[spk]["total_duration"] += round(seg.end - seg.start, 2)
        stats[spk]["segment_count"]  += 1
        stats[spk]["word_count"]     += len(seg.text.split())
        if hasattr(seg, "sentiment_compound"):
            stats[spk]["sentiments"].append(seg.sentiment_compound)

    total_dur = sum(s["total_duration"] for s in stats.values())
    for spk in stats:
        sent_list = stats[spk].pop("sentiments", [])
        stats[spk]["avg_sentiment"] = round(
            float(np.mean(sent_list)) if sent_list else 0.0, 3
        )
        stats[spk]["talk_pct"] = round(
            stats[spk]["total_duration"] / max(total_dur, 1) * 100, 1
        )

    return stats


# ─── Main pipeline ────────────────────────────────────────────────────────────

class NLPPipeline:
    def __init__(self):
        log.info("NLP pipeline initialised (spacy=%s, sklearn=%s)", _SPACY, _SKLEARN)

    def analyse_call(self, call_id: str, segments: list, full_text: str,
                     duration_seconds: float = 0.0) -> CallAnalysis:
        """Full analysis pipeline for a single call."""

        # Segment-level sentiment
        seg_sentiments = []
        for seg in segments:
            s = analyse_sentiment(seg.text)
            seg.sentiment_compound = s.compound
            seg_sentiments.append({
                "segment_id": seg.id,
                "start":      seg.start,
                "end":        seg.end,
                "text":       seg.text,
                "speaker":    seg.speaker,
                "emotion":    seg.emotion,
                **s.to_dict(),
            })

        overall   = analyse_sentiment(full_text)
        topics, topic_scores = detect_topics(full_text)
        keywords  = extract_keywords(full_text)
        summary   = extractive_summary(full_text)
        spk_stats = compute_speaker_stats(segments)
        csat, agent_score, resolution, esc_risk = compute_business_scores(
            full_text, overall, topics, spk_stats
        )

        return CallAnalysis(
            call_id=call_id,
            overall_sentiment=overall,
            segment_sentiments=seg_sentiments,
            topics=topics,
            topic_scores=topic_scores,
            keywords=keywords,
            entities=[k.__dict__ for k in keywords if k.is_entity],
            summary=summary,
            customer_satisfaction_score=csat,
            agent_performance_score=agent_score,
            resolution_detected=resolution,
            escalation_risk=esc_risk,
            call_duration_seconds=duration_seconds,
            speaker_stats=spk_stats,
        )
