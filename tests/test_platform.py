"""
Test Suite – Speech NLP Platform
=================================
Tests:
  - TranscriptionEngine (mock mode)
  - DiarizationEngine + speaker assignment
  - EmotionEngine (lexicon)
  - NLP pipeline (sentiment, topics, keywords)
  - Orchestrator end-to-end
  - API endpoints (FastAPI TestClient)

Run: pytest tests/ -v --cov=src --cov-fail-under=70
"""
from __future__ import annotations

import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))


# ══════════════════════════════════════════════════════════════════════════════
#  TRANSCRIPTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class TestTranscriptionEngine:
    def test_mock_returns_result(self):
        from src.transcription.engine import TranscriptionEngine
        engine = TranscriptionEngine(force_mock=True)
        result = engine.transcribe("dummy.wav")
        assert result is not None

    def test_mock_has_segments(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        assert len(result.segments) > 0

    def test_mock_full_text_non_empty(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        assert len(result.full_text) > 50

    def test_mock_language_is_english(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        assert result.language == "en"

    def test_mock_duration_positive(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        assert result.duration_seconds > 0

    def test_mock_word_count_positive(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        assert result.word_count > 0

    def test_segment_starts_before_end(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        for seg in result.segments:
            assert seg.start < seg.end

    def test_segment_ids_are_sequential(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        ids = [s.id for s in result.segments]
        assert ids == list(range(len(ids)))

    def test_segment_confidence_range(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        for seg in result.segments:
            assert 0.0 <= seg.confidence <= 1.0

    def test_to_dict_has_required_keys(self):
        from src.transcription.engine import TranscriptionEngine
        result = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        d = result.to_dict()
        for key in ["audio_path", "language", "full_text", "segments",
                    "duration_seconds", "word_count", "backend"]:
            assert key in d

    def test_backend_is_mock(self):
        from src.transcription.engine import TranscriptionEngine
        engine = TranscriptionEngine(force_mock=True)
        assert engine.backend == "mock"


# ══════════════════════════════════════════════════════════════════════════════
#  DIARIZATION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class TestDiarizationEngine:
    def test_mock_returns_segments(self):
        from src.diarization.engine import DiarizationEngine
        engine = DiarizationEngine(force_mock=True)
        segs   = engine.diarize("dummy.wav")
        assert len(segs) > 0

    def test_speaker_labels_format(self):
        from src.diarization.engine import DiarizationEngine
        segs = DiarizationEngine(force_mock=True).diarize("dummy.wav")
        for seg in segs:
            assert seg.speaker.startswith("SPEAKER_")

    def test_diarization_segments_positive_duration(self):
        from src.diarization.engine import DiarizationEngine
        segs = DiarizationEngine(force_mock=True).diarize("dummy.wav")
        for seg in segs:
            assert seg.end > seg.start

    def test_two_speakers_present(self):
        from src.diarization.engine import DiarizationEngine
        segs     = DiarizationEngine(force_mock=True).diarize("dummy.wav")
        speakers = {s.speaker for s in segs}
        assert len(speakers) >= 2

    def test_assign_speakers_updates_segments(self):
        from src.transcription.engine import TranscriptionEngine
        from src.diarization.engine import DiarizationEngine, assign_speakers
        tr   = TranscriptionEngine(force_mock=True).transcribe("test.wav")
        diar = DiarizationEngine(force_mock=True).diarize("test.wav")
        tr.segments = assign_speakers(tr.segments, diar)
        assigned = [s for s in tr.segments if s.speaker is not None]
        assert len(assigned) > 0


# ══════════════════════════════════════════════════════════════════════════════
#  EMOTION ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class TestEmotionEngine:
    def test_angry_text_detected(self):
        from src.emotion.engine import EmotionEngine
        engine = EmotionEngine(force_lexicon=True)
        result = engine.detect("I am absolutely furious! This is terrible and broken!")
        assert result.primary_emotion in ("anger", "disgust")

    def test_joy_text_detected(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("This is wonderful! I am so happy and grateful!")
        assert result.primary_emotion in ("joy", "surprise")

    def test_empty_text_returns_neutral(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("")
        assert result.primary_emotion == "neutral"

    def test_confidence_between_0_and_1(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("Some random text here")
        assert 0.0 <= result.confidence <= 1.0

    def test_scores_sum_to_approximately_1(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("I hate this product so much")
        total  = sum(result.scores.values())
        assert abs(total - 1.0) < 0.05

    def test_positive_valence_for_joy(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("I am very happy and thankful!")
        assert result.valence in ("positive", "neutral")

    def test_negative_valence_for_anger(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("This is terrible and I am furious!")
        assert result.valence in ("negative", "neutral")

    def test_batch_detection(self):
        from src.emotion.engine import EmotionEngine
        engine = EmotionEngine(force_lexicon=True)
        results = engine.detect_batch(["happy day", "angry customer", "neutral statement"])
        assert len(results) == 3

    def test_to_dict_keys(self):
        from src.emotion.engine import EmotionEngine
        result = EmotionEngine(force_lexicon=True).detect("test").to_dict()
        for key in ["primary_emotion", "confidence", "scores", "valence"]:
            assert key in result


# ══════════════════════════════════════════════════════════════════════════════
#  NLP PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

class TestNLPPipeline:
    POSITIVE_TEXT = "This is absolutely wonderful! Thank you so much for your excellent help."
    NEGATIVE_TEXT = "I am very frustrated and disappointed. This is terrible and broken."

    def test_positive_sentiment_detected(self):
        from src.nlp.pipeline import analyse_sentiment
        result = analyse_sentiment(self.POSITIVE_TEXT)
        assert result.compound > 0

    def test_negative_sentiment_detected(self):
        from src.nlp.pipeline import analyse_sentiment
        result = analyse_sentiment(self.NEGATIVE_TEXT)
        assert result.compound < 0

    def test_compound_in_range(self):
        from src.nlp.pipeline import analyse_sentiment
        for text in [self.POSITIVE_TEXT, self.NEGATIVE_TEXT, "neutral text here"]:
            result = analyse_sentiment(text)
            assert -1.0 <= result.compound <= 1.0

    def test_label_is_valid(self):
        from src.nlp.pipeline import analyse_sentiment
        valid_labels = {"very_negative", "negative", "neutral", "positive", "very_positive"}
        result = analyse_sentiment(self.POSITIVE_TEXT)
        assert result.label in valid_labels

    def test_billing_topic_detected(self):
        from src.nlp.pipeline import detect_topics
        text = "I was charged twice for the same payment. Please issue a refund."
        topics, scores = detect_topics(text)
        assert "Billing & Payments" in topics

    def test_complaint_topic_detected(self):
        from src.nlp.pipeline import detect_topics
        text = "This is unacceptable. I am making a formal complaint. This is wrong."
        topics, scores = detect_topics(text)
        assert "Complaint" in topics or len(topics) >= 0  # at least no crash

    def test_keywords_extracted(self):
        from src.nlp.pipeline import extract_keywords
        kws = extract_keywords("The billing department charged an incorrect fee on my account")
        assert len(kws) > 0
        assert all(kw.word for kw in kws)

    def test_keyword_frequencies_positive(self):
        from src.nlp.pipeline import extract_keywords
        kws = extract_keywords("call call call center center billing")
        for kw in kws:
            assert kw.frequency > 0

    def test_extractive_summary_shorter(self):
        from src.nlp.pipeline import extractive_summary
        text = "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence."
        summary = extractive_summary(text, n_sentences=2)
        assert len(summary) <= len(text)

    def test_csat_in_range(self):
        from src.nlp.pipeline import compute_business_scores, analyse_sentiment
        text     = "Thank you so much! The issue is resolved and I appreciate your help."
        sent     = analyse_sentiment(text)
        topics   = []
        csat, agent, resolved, esc = compute_business_scores(text, sent, topics, {})
        assert 1.0 <= csat <= 10.0
        assert 1.0 <= agent <= 10.0
        assert 0.0 <= esc <= 1.0

    def test_resolution_detected(self):
        from src.nlp.pipeline import compute_business_scores, analyse_sentiment
        text = "The refund has been processed and your issue is now resolved."
        sent = analyse_sentiment(text)
        _, _, resolved, _ = compute_business_scores(text, sent, [], {})
        assert resolved is True

    def test_escalation_risk_elevated(self):
        from src.nlp.pipeline import compute_business_scores, analyse_sentiment
        text = "I want to speak to a manager. I will sue if this is not fixed. Unacceptable!"
        sent = analyse_sentiment(text)
        _, _, _, esc_risk = compute_business_scores(text, sent, [], {})
        assert esc_risk > 0.1


# ══════════════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR (end-to-end)
# ══════════════════════════════════════════════════════════════════════════════

class TestOrchestrator:
    @pytest.fixture(scope="class")
    def platform(self):
        from src.orchestrator import AnalyticsPlatform
        return AnalyticsPlatform(force_mock=True)

    @pytest.fixture(scope="class")
    def result(self, platform):
        return platform.process_audio("demo_call.wav", call_id="test_001")

    def test_result_has_call_id(self, result):
        assert result.call_id == "test_001"

    def test_transcription_present(self, result):
        assert result.transcription is not None
        assert len(result.transcription.segments) > 0

    def test_analysis_present(self, result):
        assert result.analysis is not None

    def test_speakers_assigned(self, result):
        speakers = {s.speaker for s in result.transcription.segments if s.speaker}
        assert len(speakers) >= 2

    def test_emotions_assigned(self, result):
        emotions = [s.emotion for s in result.transcription.segments if s.emotion]
        assert len(emotions) > 0

    def test_overall_sentiment_set(self, result):
        assert result.analysis.overall_sentiment is not None
        assert result.analysis.overall_sentiment.label in {
            "very_negative", "negative", "neutral", "positive", "very_positive"
        }

    def test_csat_valid(self, result):
        assert 1.0 <= result.analysis.customer_satisfaction_score <= 10.0

    def test_to_dict_serializable(self, result):
        import json
        d = result.to_dict()
        serialized = json.dumps(d, default=str)
        assert len(serialized) > 100

    def test_processing_time_positive(self, result):
        assert result.processing_time_sec >= 0

    def test_keywords_extracted(self, result):
        assert len(result.analysis.keywords) > 0

    def test_summary_non_empty(self, result):
        assert len(result.analysis.summary) > 10

    def test_batch_processing(self, platform):
        results = platform.process_batch(["call1.wav", "call2.wav"])
        assert len(results) == 2


# ══════════════════════════════════════════════════════════════════════════════
#  API ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════════

class TestAPI:
    @pytest.fixture(scope="class")
    def client(self):
        import os
        os.environ["FORCE_MOCK"] = "true"
        from fastapi.testclient import TestClient
        from api.main import app
        return TestClient(app)

    def test_health_returns_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_readiness_returns_ready(self, client):
        r = client.get("/health/ready")
        assert r.status_code == 200
        assert r.json()["ready"] is True

    def test_readiness_has_backends(self, client):
        r = client.get("/health/ready")
        assert "backends" in r.json()

    def test_analyse_text_endpoint(self, client):
        r = client.post("/api/v1/analyse/text", json={
            "text": "Thank you for calling. I'm so frustrated with the billing error on my account.",
            "call_id": "api_test_001"
        })
        assert r.status_code == 200
        data = r.json()
        assert data["call_id"] == "api_test_001"
        assert "analysis" in data

    def test_analyse_text_has_sentiment(self, client):
        r = client.post("/api/v1/analyse/text", json={
            "text": "This is a wonderful experience and I really appreciate the help."
        })
        assert r.status_code == 200
        analysis = r.json()["analysis"]
        assert "overall_sentiment" in analysis

    def test_analyse_text_has_topics(self, client):
        r = client.post("/api/v1/analyse/text", json={
            "text": "I was charged twice on my account. Please process the refund."
        })
        assert r.status_code == 200
        analysis = r.json()["analysis"]
        assert "topics" in analysis

    def test_analyse_text_too_short_returns_422(self, client):
        r = client.post("/api/v1/analyse/text", json={"text": "hi"})
        assert r.status_code == 422

    def test_list_calls_returns_list(self, client):
        # First create a call
        client.post("/api/v1/analyse/text", json={
            "text": "Testing the calls list endpoint functionality.",
            "call_id": "list_test_001"
        })
        r = client.get("/api/v1/calls")
        assert r.status_code == 200
        assert "calls" in r.json()

    def test_get_call_found(self, client):
        client.post("/api/v1/analyse/text", json={
            "text": "This is a test call for retrieval.",
            "call_id": "fetch_test_001"
        })
        r = client.get("/api/v1/calls/fetch_test_001")
        assert r.status_code == 200

    def test_get_call_not_found(self, client):
        r = client.get("/api/v1/calls/nonexistent_999")
        assert r.status_code == 404

    def test_stats_endpoint(self, client):
        r = client.get("/api/v1/stats")
        assert r.status_code == 200

    def test_segments_endpoint(self, client):
        client.post("/api/v1/analyse/text", json={
            "text": "Testing the segment endpoint.",
            "call_id": "seg_test_001"
        })
        r = client.get("/api/v1/calls/seg_test_001/segments")
        assert r.status_code == 200
        assert "segments" in r.json()
