# VaakSetu — Code-Mixed Sentiment & Emotion Analysis for Dravidian Social Media Text

VaakSetu is an end-to-end Multi-Task Learning (MTL) NLP analytics platform for **Telugu, Tamil, Kannada, and Malayalam** code-mixed social media text (written in both Romanised and native scripts).

## Key Features & SRS Coverage

- **FR-01 — Preprocessing & Script Pipeline** ([`vaaksetu/preprocessing/`](vaaksetu/preprocessing/)):
  - Unicode block Script Detector (`Roman`, `Devanagari`, `Telugu`, `Kannada`, `Tamil`, `Malayalam`).
  - Colloquial phonetic normalizer + **Aksharamukha** Roman-to-native transliterator (including Python 3.15 `ast.Str` compatibility).
  - WordPiece / HuggingFace `AutoTokenizer` wrapper capped at `MAX_SEQ_LENGTH = 128`.
- **FR-02 — Multi-Task Learning (MTL) Architecture** ([`vaaksetu/models/mtl_model.py`](vaaksetu/models/mtl_model.py)):
  - Shared Transformer / HuggingFace (`MuRIL`, `IndicBERT`, `XLM-R`) encoder with 3 simultaneous task heads:
    1. **Sentiment Classifier (4-class + Softmax):** `Positive`, `Negative`, `Neutral`, `Mixed-Feelings`.
    2. **Offensive Language Detector (Binary + Sigmoid):** `Offensive` vs `Not Offensive`.
    3. **Emotion Recogniser (6-class + Softmax):** `Joy`, `Anger`, `Sadness`, `Fear`, `Surprise`, `Disgust`.
  - Combined weighted loss `L_total = alpha * L_sentiment + beta * L_offensive + gamma * L_emotion` with validation grid search, class-imbalance weighting, minority oversampling, and **GradNorm** adaptive weighting.
- **FR-03 — Low-Resource Back-Translation Augmentation** ([`vaaksetu/augmentation/back_translator.py`](vaaksetu/augmentation/back_translator.py)):
  - Generates **2x synthetic training samples** for Kannada & Malayalam (supports IndicTrans2 weights + local semantic round-trip fallback), tagged `is_augmented=True` and strictly excluded from validation/test splits.
- **FR-04 — Cross-Lingual Transfer** ([`vaaksetu/models/trainer.py`](vaaksetu/models/trainer.py)):
  - Zero-shot evaluation (Telugu-trained model evaluated directly on Kannada/Malayalam) and **32-shot** few-shot fine-tuning.
- **FR-05 & FR-06 — Live Stream & Streamlit + Plotly Dashboard** ([`dashboard/app.py`](dashboard/app.py)):
  - Twitter/X API v2 Filtered Stream ingestion with automatic **Hasoc 2023 / DravidianCodeMix** fallback stream at >50 tweets/min and 30-second auto-refresh.
  - Sentiment distribution pie chart, offensive content rate line graph, 6-class emotion bar chart, language view toggle (`Telugu`, `Tamil`, `Kannada`, `Malayalam`, `All`), recent tweets table, and single-post **per-token attention heatmap**.
- **FR-07 — Benchmarking & Ablations** ([`vaaksetu/models/benchmark.py`](vaaksetu/models/benchmark.py)):
  - Macro-F1 evaluation comparing MuRIL MTL, IndicBERT MTL, Single-Task MuRIL, XLM-R baseline, back-translation augmentation ablation, and cross-lingual transfer.
- **SQLite Persistence & REST API** ([`vaaksetu/db/database.py`](vaaksetu/db/database.py), [`api/server.py`](api/server.py)):
  - Persistent storage for analyzed posts, uploaded corpora (up to 100K examples via CSV/JSON/JSONL), stream sessions, and experiment runs.

---

## Project Structure

```text
c:\Vaaksetu pro\
├── app.py                        # Streamlit / HuggingFace Spaces entrypoint
├── api/
│   └── server.py                 # Starlette + Uvicorn REST API backend
├── dashboard/
│   └── app.py                    # Multi-tab Streamlit + Plotly analytics UI
├── vaaksetu/
│   ├── config.py                 # Labels, language codes, NFR targets, paths
│   ├── db/database.py            # SQLite repository (posts, corpus, runs, streams)
│   ├── preprocessing/            # Script detector, Aksharamukha transliterator, tokenizer
│   ├── models/                   # PyTorch MTL model, trainer, predictor, benchmark suite
│   ├── augmentation/             # IndicTrans2 2x back-translation augmentation
│   ├── data/datasets.py          # Curated DravidianCodeMix/Hasoc/Telugu corpus & upload parser
│   └── streaming/twitter_stream.py # Twitter/X v2 Filtered Stream & fallback stream manager
├── tests/
│   └── test_vaaksetu.py          # End-to-end pytest verification suite
├── requirements.txt
├── Dockerfile
├── docker-compose.yml
└── .env.example
```

---

## Installation & Execution

### 1. Local Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

*(Optional)* Copy `.env.example` to `.env` and set `TWITTER_BEARER_TOKEN` to connect to the live Twitter/X v2 Filtered Stream API. Without a token, VaakSetu automatically uses the Hasoc/DravidianCodeMix live fallback stream.

### 2. Run the Full-Stack React + FastAPI Application (Recommended)

#### Terminal 1 — FastAPI + SQLite (`vaaksetu_records.db`) Backend
```powershell
cd backend
python -m uvicorn main:app --reload --port 8000
```

#### Terminal 2 — React + Vite + Tailwind CSS v4 Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open **`http://localhost:5173`** in your browser.

### 3. Run the Streamlit Dashboard (Alternative UI)

```bash
python -m streamlit run app.py
```

Open `http://localhost:8501` in your browser.

Key endpoints:
- `GET /health`
- `POST /api/analyze` — `{"text": "Ee movie chala bagundi!", "language": "Telugu"}`
- `GET /api/analytics?language=All`
- `POST /api/stream/start`, `POST /api/stream/stop`, `POST /api/stream/tick`, `GET /api/stream/status`
- `POST /api/corpus/upload`, `POST /api/augment`
- `GET /api/benchmarks`, `POST /api/benchmarks/run`

### 4. Run Tests

```bash
python -m pytest -v
```

### 5. Docker / HuggingFace Spaces Deployment

```bash
docker compose up --build
```
- Dashboard: `http://localhost:8501`
- REST API: `http://localhost:8000`
