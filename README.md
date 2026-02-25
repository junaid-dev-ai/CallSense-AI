# 🎙 CallSense AI — Speech-to-Text + NLP Analytics Platform

> **Call center intelligence pipeline**: Upload audio → Transcribe → Diarize speakers → Detect emotions → Extract insights → Business impact dashboard.

![Architecture](docs/architecture.svg)

---

## 🎯 Business Case

Modern call centers generate hundreds of hours of audio daily. **CallSense AI** automates the full analytics pipeline:

| Without CallSense AI | With CallSense AI |
|---|---|
| Manual QA sampling (~5% of calls) | 100% automated analysis |
| Days to spot sentiment trends | Real-time escalation alerts |
| Subjective agent scoring | Objective NLP-derived CSAT |
| No speaker-level insight | Per-speaker emotion + talk time |

---

## ✨ Feature Overview

### 🎙 Speech Pipeline
| Feature | Technology | Fallback |
|---|---|---|
| **Transcription** | faster-whisper (CTranslate2) | openai-whisper |
| **Speaker Diarization** | pyannote.audio 3.1 (neural) | Energy-based heuristic |
| **Word Timestamps** | Whisper word-level alignment | Segment-level |
| **Language Detection** | Whisper auto-detect | Configurable |

### 🧠 NLP Analytics
| Signal | Method |
|---|---|
| Sentiment (per segment) | VADER + TextBlob ensemble |
| Emotion (7 classes) | DistilRoBERTa → NRC Lexicon fallback |
| Topic Detection | Rule-based NLU (10 call-center topics) |
| Keyword Extraction | TF-IDF + spaCy NER |
| Call Summary | Extractive sentence scoring |
| CSAT Score | NLP-derived 1–10 scale |
| Escalation Risk | Multi-signal 0–1 score |
| Resolution Detection | Keyword + sentiment pattern matching |

### 📊 Streamlit Dashboard
- Speaker-colour-coded transcript with emotion badges
- Sentiment timeline (compound score per segment)
- Topic radar chart + keyword cloud
- Per-speaker emotion breakdown
- Business KPI scorecards with action recommendations
- Audio upload + text paste + REST API integration

### ⚡ API (FastAPI)
- `POST /api/v1/analyse` — upload audio file
- `POST /api/v1/analyse/text` — analyse transcript text
- `GET  /api/v1/calls/{id}` — retrieve full analysis
- `GET  /api/v1/stats` — aggregate dashboard metrics
- `WS   /ws/progress/{job_id}` — real-time processing updates
- OpenAPI docs at `/docs`

---

## 🚀 Quick Start

### 1. Install (core NLP, no audio deps)
```bash
git clone https://github.com/junaid-dev-ai/CallSense-AI.git
cd CallSense-AI
pip install -r requirements.txt
python -c "import nltk; nltk.download('vader_lexicon'); nltk.download('punkt')"
```

### 2. Launch Dashboard (demo mode — no audio needed)
```bash
cd dashboard
streamlit run app.py
# → http://localhost:8501
```

### 3. Launch REST API
```bash
FORCE_MOCK=true uvicorn api.main:app --reload
# → http://localhost:8000/docs
```

### 4. With Real Audio (Whisper)
```bash
pip install faster-whisper librosa soundfile
python - <<'EOF'
from src.orchestrator import AnalyticsPlatform
platform = AnalyticsPlatform(model_size="base")
result   = platform.process_audio("call_001.wav")
print(f"CSAT: {result.analysis.customer_satisfaction_score:.1f}/10")
print(f"Topics: {result.analysis.topics}")
print(f"Summary: {result.analysis.summary}")
EOF
```

### 5. With Speaker Diarization (pyannote)
```bash
pip install pyannote.audio
# Get token: https://hf.co/pyannote/speaker-diarization-3.1
HF_TOKEN=your_token python -c "
from src.orchestrator import AnalyticsPlatform
p = AnalyticsPlatform(model_size='small', hf_token='your_token')
r = p.process_audio('call.wav', num_speakers=2)
for seg in r.transcription.segments:
    print(f'{seg.speaker} [{seg.start:.1f}s]: {seg.text}  [{seg.emotion}]')
"
```

---

## 🐳 Docker

```bash
# Full stack (API + Dashboard)
docker compose up -d

# API only
docker build -t callsense-api .
docker run -p 8000:8000 -e FORCE_MOCK=false callsense-api
```

---

## 🧪 Tests

```bash
pip install pytest pytest-cov
FORCE_MOCK=true pytest tests/ -v --cov=src --cov=api --cov-report=term-missing
# 40+ tests · ~80% coverage
```

---

## 📁 Project Structure

```
callsense-ai/
├── src/
│   ├── transcription/engine.py    # Whisper multi-backend transcription
│   ├── diarization/engine.py      # pyannote + energy-based diarization
│   ├── emotion/engine.py          # 7-class emotion detection
│   ├── nlp/pipeline.py            # Sentiment, topics, keywords, CSAT
│   └── orchestrator.py            # Full pipeline coordinator
├── api/
│   └── main.py                    # FastAPI REST + WebSocket
├── dashboard/
│   └── app.py                     # Streamlit executive dashboard
├── tests/
│   └── test_platform.py           # 40+ unit + integration tests
├── docs/
│   └── architecture.svg
├── Dockerfile
├── docker-compose.yml
├── .github/workflows/ci.yml       # Lint → test → Docker build → demo run
└── requirements.txt
```

---

## 🔬 Senior-Level Technical Highlights

| Feature | Details |
|---|---|
| **Multi-backend auto-selection** | faster-whisper → openai-whisper → mock, chosen at runtime |
| **Graceful degradation** | Every component has a fallback — no hard dependency failures |
| **WebSocket streaming** | Real-time transcription progress without polling |
| **Mock mode** | Full pipeline runs with zero audio/model files — ideal for CI/CD |
| **CSAT derivation** | Multi-signal scoring: sentiment + resolution + politeness signals |
| **Escalation scoring** | 10+ escalation keyword patterns + sentiment intensity |
| **Docker multi-stage** | Builder + runtime stages, non-root user, health checks |
| **6-stage CI/CD** | lint → test (matrix) → docker build → demo run → artifact upload |

---

## 🔧 Configuration

| Env Variable | Default | Description |
|---|---|---|
| `WHISPER_MODEL` | `base` | tiny / base / small / medium / large-v3 |
| `FORCE_MOCK` | `false` | Skip audio processing (demo/CI) |
| `HF_TOKEN` | `""` | HuggingFace token for pyannote |
| `MAX_FILE_SIZE_MB` | `200` | Max upload size |
| `UPLOAD_DIR` | `data/uploads` | Audio storage path |
| `RESULTS_DIR` | `data/processed` | JSON results path |

---

## 📄 License

MIT — built for Upwork portfolio demonstrating production ML engineering.
