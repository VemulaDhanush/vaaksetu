"""FastAPI backend for VAAKSETU (React + Vite + SQLite vaaksetu_records.db)."""

from __future__ import annotations

from contextlib import asynccontextmanager
import html
import os
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.audio_asr import transcribe_wav_base64
from backend.database import get_records_db
from backend.media_extract import extract_document_text, extract_image_ocr
from backend.nlp_engine import preprocess_dravidian_text, run_mtl_inference
from vaaksetu.augmentation import IndicBackTranslator
from vaaksetu.config import CODE_TO_LANGUAGE, FEW_SHOT_K, LANGUAGE_CODES
from vaaksetu.data import ensure_corpus_seeded
from vaaksetu.db import get_db as get_core_db
from vaaksetu.models import VaakSetuTrainer, get_predictor
from vaaksetu.models.benchmark import run_benchmark_and_ablation_suite
from vaaksetu.streaming.twitter_stream import STREAM_REPLAY_POOL


class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=1)
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=4)


class LoginRequest(BaseModel):
    email: str = Field(..., min_length=3)
    password: str = Field(..., min_length=1)


class UpdateNameRequest(BaseModel):
    email: str = Field(..., min_length=3)
    full_name: str = Field(..., min_length=1)


class AnalyzeRequest(BaseModel):
    user_email: str = Field(default="guest@vaaksetu.local")
    text: str = Field(..., min_length=1)
    source_type: str = Field(default="text")
    language_hint: str = Field(default="auto")
    backbone: str = Field(default="muril")
    save: bool = Field(default=True)


class AugmentRequest(BaseModel):
    languages: List[str] = Field(default=["Kannada", "Malayalam"])
    multiplier: int = Field(default=2, ge=1, le=3)


class CrossLingualRequest(BaseModel):
    target_language: str = Field(default="Kannada")


class TrainMTLRequest(BaseModel):
    alpha: float = Field(default=1.0, ge=0.1, le=3.0)
    beta: float = Field(default=0.9, ge=0.1, le=3.0)
    gamma: float = Field(default=1.1, ge=0.1, le=3.0)
    use_gradnorm: bool = Field(default=True)
    epochs: int = Field(default=12, ge=4, le=30)


class TranscribeAudioRequest(BaseModel):
    filename: str = Field(default="audio.wav")
    wav_base64: str = Field(..., min_length=16)
    language_hint: str = Field(default="auto")


class DocumentExtractRequest(BaseModel):
    filename: str = Field(default="document.txt")
    content_base64: str = Field(..., min_length=4)


class ImageOcrRequest(BaseModel):
    filename: str = Field(default="image.png")
    image_base64: str = Field(..., min_length=16)
    language_hint: str = Field(default="auto")


def _clean_social_noise(text: str) -> str:
    """Unicode NFC normalization + social noise cleanup preserving code-mixed markers."""
    nfc = unicodedata.normalize("NFC", text).strip()
    no_urls = re.sub(r"https?://\S+|www\.\S+", "", nfc)
    # Collapse 3+ repeated characters (e.g., bagundiiii -> bagundii)
    collapsed = re.sub(r"(.)\1{2,}", r"\1\1", no_urls)
    return re.sub(r"\s+", " ", collapsed).strip()


def _map_script_category(primary_script: str, is_code_mixed: bool) -> str:
    if is_code_mixed:
        return "code_mixed"
    if primary_script in ("Telugu", "Tamil", "Kannada", "Malayalam"):
        return "native"
    return "romanized"


def _build_linguistic_note(lang_name: str, script_cat: str, sent: str, off: str, emo: str) -> str:
    return (
        f"Detected {lang_name} ({script_cat.replace('_', '-')} script). "
        f"Shared-encoder MTL heads converged on {sent} sentiment, {off.lower()} safety flag, "
        f"and {emo} emotion."
    )


@asynccontextmanager
async def _lifespan(_app: FastAPI):
    get_records_db().init_db()
    yield


app = FastAPI(title="VAAKSETU Multi-Task NLP API", version="2.0.0", lifespan=_lifespan)

_allowed_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
_env_frontend = os.environ.get("FRONTEND_URL", "").strip().rstrip("/")
if _env_frontend and _env_frontend not in _allowed_origins:
    _allowed_origins.append(_env_frontend)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_origin_regex=r"https://.*\.vercel\.app|https://.*\.netlify\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> Dict[str, Any]:
    db = get_records_db()
    return {"status": "ok", "database": db.backend_name, "service": "VAAKSETU FastAPI"}


@app.post("/api/register")
def register(payload: RegisterRequest) -> Dict[str, Any]:
    try:
        user = get_records_db().register_user(
            full_name=payload.full_name,
            email=payload.email,
            password=payload.password,
        )
        return {"user": user}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/login")
def login(payload: LoginRequest) -> Dict[str, Any]:
    try:
        user = get_records_db().authenticate_user(
            email=payload.email,
            password=payload.password,
        )
        return {"user": user}
    except ValueError as exc:
        raise HTTPException(status_code=401, detail=str(exc))


@app.patch("/api/user/name")
def update_user_name(payload: UpdateNameRequest) -> Dict[str, Any]:
    try:
        user = get_records_db().update_user_name(
            email=payload.email,
            new_name=payload.full_name,
        )
        return {"user": user}
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))


@app.post("/api/analyze")
def analyze_text(payload: AnalyzeRequest) -> Dict[str, Any]:
    raw = payload.text.strip()
    if not raw:
        raise HTTPException(status_code=400, detail="Input text is empty.")

    hint = payload.language_hint.lower().strip()
    if hint not in ("te", "ta", "kn", "ml", "hi"):
        hint = LANGUAGE_CODES.get(payload.language_hint.title(), "auto")

    prep = preprocess_dravidian_text(raw, lang_hint=hint)
    if not prep["cleaned_text"]:
        raise HTTPException(status_code=400, detail="Input text is empty after normalization.")

    inf = run_mtl_inference(prep, backbone=payload.backbone)
    token_attentions = [
        {"token": t["token"], "weight": round(float(t["score"]), 4)}
        for t in inf["tokenAttentions"]
    ]
    sent_label = "Mixed-Feelings" if inf["sentiment"]["label"] == "Mixed Feelings" else inf["sentiment"]["label"]
    sent_probs = {
        ("Mixed-Feelings" if k == "Mixed Feelings" else k): v
        for k, v in inf["sentiment"]["probabilities"].items()
    }

    record_payload = {
        "user_email": payload.user_email,
        "source_type": payload.source_type,
        "original_text": prep["original_text"],
        "normalized_text": prep["normalized_text"],
        "detected_language": prep["detected_language"],
        "detected_script": prep["detected_script"],
        "backbone": inf["backbone"],
        "sentiment_label": sent_label,
        "sentiment_conf": float(inf["sentiment"]["confidence"]),
        "sentiment_probs": sent_probs,
        "offensive_label": inf["offensive"]["label"],
        "offensive_prob": float(inf["offensive"]["probabilityOffensive"]),
        "emotion_label": inf["emotion"]["label"],
        "emotion_conf": float(inf["emotion"]["confidence"]),
        "emotion_probs": inf["emotion"]["probabilities"],
        "token_attentions": token_attentions,
        "linguistic_note": inf["linguistic_note"],
        "latency_ms": float(inf["latency_ms"]),
        "preprocessing_trace": {
            "nfc_cleaned": prep["cleaned_text"],
            "primary_script": prep["detected_script"],
            "token_count": len(prep["tokens"]),
        },
    }

    # Never persist demo/live stream classifications into user SQLite records
    if payload.save and payload.source_type != "stream":
        saved = get_records_db().insert_analysis(record_payload)
        saved["preprocessing_trace"] = record_payload["preprocessing_trace"]
        return saved
    return {**record_payload, "id": None, "created_at_ms": int(time.time() * 1000)}


@app.get("/api/analyses/{email}")
def list_analyses(email: str) -> Dict[str, Any]:
    rows = get_records_db().get_analyses(email=email)
    return {"count": len(rows), "records": rows}


@app.delete("/api/analyses/clear/{email}")
def clear_user_analyses(email: str) -> Dict[str, Any]:
    removed = get_records_db().clear_analyses(email=email)
    return {"cleared": removed}


@app.delete("/api/analyses/{record_id}")
def delete_single_analysis(record_id: int) -> Dict[str, Any]:
    deleted = get_records_db().delete_analysis(record_id=record_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Record not found.")
    return {"deleted": True, "id": record_id}


@app.post("/api/audio/transcribe")
def transcribe_uploaded_audio(payload: TranscribeAudioRequest) -> Dict[str, Any]:
    try:
        return transcribe_wav_base64(
            wav_base64=payload.wav_base64,
            language_hint=payload.language_hint,
            filename=payload.filename,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/document/extract")
def extract_uploaded_document(payload: DocumentExtractRequest) -> Dict[str, Any]:
    try:
        return extract_document_text(
            filename=payload.filename,
            content_base64=payload.content_base64,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/image/ocr")
def extract_uploaded_image_ocr(payload: ImageOcrRequest) -> Dict[str, Any]:
    try:
        return extract_image_ocr(
            filename=payload.filename,
            image_base64=payload.image_base64,
            language_hint=payload.language_hint,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/stream/samples")
def stream_samples() -> Dict[str, Any]:
    return {"samples": STREAM_REPLAY_POOL}


@app.get("/api/benchmarks")
def list_benchmarks() -> Dict[str, Any]:
    db = get_core_db()
    runs = db.get_experiment_runs()
    if not runs:
        runs = run_benchmark_and_ablation_suite(db, reset_existing=True)
    return {"runs": runs}


@app.post("/api/benchmarks/run")
def rerun_benchmarks() -> Dict[str, Any]:
    db = get_core_db()
    runs = run_benchmark_and_ablation_suite(db, reset_existing=True)
    return {"count": len(runs), "runs": runs}


@app.post("/api/augment")
def augment_low_resource(payload: AugmentRequest) -> Dict[str, Any]:
    db = get_core_db()
    ensure_corpus_seeded(db)
    base_train = db.get_corpus_examples(split="train", include_augmented=False, limit=5000)
    langs = tuple(l for l in payload.languages if l in ("Kannada", "Malayalam", "Telugu", "Tamil"))
    if not langs:
        langs = ("Kannada", "Malayalam")

    bt = IndicBackTranslator()
    synthetic = bt.augment_low_resource(
        base_train, target_languages=langs, multiplier=payload.multiplier
    )
    inserted = db.insert_corpus_examples(synthetic)
    source_subset = [r for r in base_train if r["language"] in langs]
    samples = []
    for idx, src in enumerate(source_subset[:4]):
        aug_match = synthetic[idx * payload.multiplier] if idx * payload.multiplier < len(synthetic) else None
        samples.append(
            {
                "language": src["language"],
                "original": src["text"],
                "synthetic_v1": aug_match["text"] if aug_match else "",
                "sentiment": src["sentiment_label"],
                "emotion": src["emotion_label"],
            }
        )
    return {
        "original_count": len(source_subset),
        "generated": len(synthetic),
        "inserted": inserted,
        "target_languages": list(langs),
        "excluded_from_eval": True,
        "samples": samples,
    }


@app.post("/api/cross-lingual")
def cross_lingual_transfer(payload: CrossLingualRequest) -> Dict[str, Any]:
    target = payload.target_language if payload.target_language in ("Kannada", "Malayalam", "Tamil") else "Kannada"
    db = get_core_db()
    ensure_corpus_seeded(db)
    te_train = db.get_corpus_examples(language="Telugu", split="train", include_augmented=False)
    tgt_train = db.get_corpus_examples(language=target, split="train", include_augmented=False)
    tgt_test = db.get_corpus_examples(language=target, split="test", include_augmented=False)

    trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased")
    res = trainer.evaluate_cross_lingual_transfer(
        te_train, tgt_train, tgt_test, target_language=target, few_shot_k=FEW_SHOT_K
    )
    return res


@app.post("/api/train")
def train_mtl(payload: TrainMTLRequest) -> Dict[str, Any]:
    db = get_core_db()
    ensure_corpus_seeded(db)
    train_rows = db.get_corpus_examples(split="train", include_augmented=True, limit=5000)
    test_rows = db.get_corpus_examples(split="test", include_augmented=False, limit=5000)

    trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased")
    model, hist = trainer.train_model(
        train_rows,
        epochs=payload.epochs,
        alpha=payload.alpha,
        beta=payload.beta,
        gamma=payload.gamma,
        use_gradnorm=payload.use_gradnorm,
    )
    metrics = trainer.evaluate(model, test_rows)
    get_predictor().reload_model(model)
    return {"metrics": metrics, "history": hist}


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def root_info() -> HTMLResponse:
    return HTMLResponse(
        """
        <html><body style="font-family:Inter,sans-serif;background:#0b1120;color:#f8fafc;padding:40px;">
        <h2>VAAKSETU FastAPI Backend Running</h2>
        <p>Open the React UI: <a style="color:#38bdf8;" href="http://localhost:5173">http://localhost:5173</a></p>
        <p>Open the Colorful DB Explorer: <a style="color:#00ed64;" href="/db-view">/db-view</a></p>
        <p>Open Swagger API Docs: <a style="color:#a5b4fc;" href="/docs">/docs</a></p>
        </body></html>
        """
    )


@app.get("/db-view", response_class=HTMLResponse)
@app.get("/db-view/", response_class=HTMLResponse, include_in_schema=False)
def view_database_tables() -> HTMLResponse:
    """Render a MongoDB Compass-style colorful SQLite Database Explorer."""
    import json as _json

    db = get_records_db()
    with sqlite3.connect(str(db.db_path)) as conn:
        conn.row_factory = sqlite3.Row
        users = [
            dict(r)
            for r in conn.execute(
                "SELECT id, full_name, email, created_at FROM users ORDER BY id DESC"
            ).fetchall()
        ]
        analyses_raw = conn.execute(
            """
            SELECT id, user_email, source_type, detected_language, detected_script,
                   backbone, original_text, normalized_text,
                   sentiment_label, sentiment_conf, sentiment_probs_json,
                   offensive_label, offensive_prob,
                   emotion_label, emotion_conf, emotion_probs_json,
                   linguistic_note, latency_ms, created_at_ms
            FROM analyses
            ORDER BY id DESC
            LIMIT 150
            """
        ).fetchall()

    analyses = []
    for row in analyses_raw:
        item = dict(row)
        item["sentiment_probs"] = _json.loads(item.pop("sentiment_probs_json", "{}"))
        item["emotion_probs"] = _json.loads(item.pop("emotion_probs_json", "{}"))
        analyses.append(item)

    payload_json = _json.dumps(
        {"db_path": str(db.db_path), "users": users, "analyses": analyses},
        ensure_ascii=False,
    )

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>VAAKSETU DB Explorer — MongoDB Compass Style</title>
<style>
  :root {{
    --bg: #0b1120; --panel: #111827; --card: #161f33; --border: #243047;
    --emerald: #00ed64; --teal: #14b8a6; --indigo: #818cf8; --amber: #fbbf24;
    --rose: #fb7185; --cyan: #38bdf8; --text: #f1f5f9; --muted: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: Inter, Segoe UI, sans-serif; background: var(--bg); color: var(--text); display: flex; min-height: 100vh; }}
  .side {{ width: 250px; background: #070c17; border-right: 1px solid var(--border); padding: 18px 14px; flex-shrink: 0; display: flex; flex-direction: column; gap: 14px; }}
  .brand {{ display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 12px; background: linear-gradient(135deg, rgba(0,237,100,0.12), rgba(20,184,166,0.08)); border: 1px solid rgba(0,237,100,0.28); }}
  .leaf {{ width: 32px; height: 32px; border-radius: 9px; background: linear-gradient(135deg, #00ed64, #059669); color: #052e16; font-weight: 900; display: flex; align-items: center; justify-content: center; }}
  .db-title {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); padding: 0 8px; }}
  .col-btn {{ width: 100%; text-align: left; border: 1px solid transparent; background: transparent; color: var(--muted); padding: 10px 12px; border-radius: 10px; font-weight: 600; font-size: 13px; cursor: pointer; display: flex; justify-content: space-between; align-items: center; }}
  .col-btn.active {{ background: rgba(0,237,100,0.13); border-color: rgba(0,237,100,0.4); color: #6ee7b7; }}
  .cnt {{ font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #1e293b; color: #cbd5e1; }}
  .main {{ flex: 1; padding: 22px 26px; overflow-x: auto; }}
  .topbar {{ display: flex; justify-content: space-between; align-items: center; gap: 14px; flex-wrap: wrap; margin-bottom: 18px; }}
  .topbar h1 {{ margin: 0; font-size: 20px; display: flex; align-items: center; gap: 10px; }}
  .pill-green {{ font-size: 11px; padding: 3px 10px; border-radius: 999px; background: rgba(0,237,100,0.14); color: var(--emerald); border: 1px solid rgba(0,237,100,0.35); }}
  .controls {{ display: flex; gap: 8px; flex-wrap: wrap; align-items: center; }}
  .view-switch {{ display: inline-flex; background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 3px; }}
  .view-btn {{ border: none; background: transparent; color: var(--muted); padding: 6px 12px; border-radius: 8px; font-size: 12px; font-weight: 700; cursor: pointer; }}
  .view-btn.active {{ background: linear-gradient(90deg, #059669, #10b981); color: #fff; }}
  .search {{ background: var(--panel); border: 1px solid var(--border); color: var(--text); padding: 8px 12px; border-radius: 10px; font-size: 12px; outline: none; width: 220px; }}
  .btn {{ border: 1px solid var(--border); background: var(--panel); color: var(--text); padding: 8px 12px; border-radius: 10px; font-size: 12px; font-weight: 700; cursor: pointer; }}
  .btn:hover {{ border-color: var(--emerald); color: var(--emerald); }}
  .stats {{ display: grid; grid-template-columns: repeat(4, minmax(140px, 1fr)); gap: 12px; margin-bottom: 18px; }}
  .stat {{ background: var(--card); border: 1px solid var(--border); border-top: 3px solid var(--emerald); border-radius: 12px; padding: 12px 14px; }}
  .stat.indigo {{ border-top-color: var(--indigo); }}
  .stat.amber {{ border-top-color: var(--amber); }}
  .stat.cyan {{ border-top-color: var(--cyan); }}
  .stat small {{ color: var(--muted); font-size: 11px; text-transform: uppercase; }}
  .stat b {{ display: block; font-size: 20px; margin-top: 4px; }}
  .table-wrap {{ background: var(--panel); border: 1px solid var(--border); border-radius: 14px; overflow-x: auto; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th {{ text-align: left; padding: 11px 12px; background: #0d1526; color: #93c5fd; border-bottom: 1px solid var(--border); font-size: 11px; text-transform: uppercase; white-space: nowrap; }}
  td {{ padding: 10px 12px; border-bottom: 1px solid #1e293b; vertical-align: middle; }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.06); }}
  .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; }}
  .b-green {{ background: rgba(16,185,129,0.16); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.35); }}
  .b-red {{ background: rgba(244,63,94,0.16); color: #fda4af; border: 1px solid rgba(244,63,94,0.35); }}
  .b-amber {{ background: rgba(245,158,11,0.16); color: #fcd34d; border: 1px solid rgba(245,158,11,0.35); }}
  .b-indigo {{ background: rgba(99,102,241,0.18); color: #a5b4fc; border: 1px solid rgba(99,102,241,0.35); }}
  .b-cyan {{ background: rgba(6,182,212,0.16); color: #67e8f9; border: 1px solid rgba(6,182,212,0.35); }}
  .docs {{ display: grid; gap: 12px; }}
  .doc-card {{ background: var(--panel); border: 1px solid var(--border); border-left: 4px solid var(--emerald); border-radius: 12px; padding: 14px 16px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; line-height: 1.55; overflow-x: auto; }}
  .jk {{ color: #38bdf8; }} .js {{ color: #6ee7b7; }} .jn {{ color: #fbbf24; }}
  @media (max-width: 820px) {{ body {{ flex-direction: column; }} .side {{ width: 100%; }} .stats {{ grid-template-columns: 1fr 1fr; }} }}
</style></head><body>
  <aside class="side">
    <div class="brand">
      <div class="leaf">DB</div>
      <div><div style="font-weight:800;font-size:13px;">VaakSetu Atlas</div><div style="font-size:11px;color:#6ee7b7;">vaaksetu_records.db</div></div>
    </div>
    <div class="db-title">Collections / Tables</div>
    <button id="nav-analyses" class="col-btn active" onclick="selectCol('analyses')"><span>📄 analyses</span><span id="cnt-analyses" class="cnt">0</span></button>
    <button id="nav-users" class="col-btn" onclick="selectCol('users')"><span>👤 users</span><span id="cnt-users" class="cnt">0</span></button>
    <div style="margin-top:auto;font-size:11px;color:#64748b;padding:8px;">SQLite3 WAL • Real-Time Sync</div>
  </aside>

  <main class="main">
    <div class="topbar">
      <h1><span id="col-heading">vaaksetu_records.analyses</span> <span class="pill-green">● Connected</span></h1>
      <div class="controls">
        <input id="q" class="search" placeholder="Filter documents / email / text..." oninput="render()" />
        <div class="view-switch">
          <button id="vb-table" class="view-btn active" onclick="setView('table')">Table View</button>
          <button id="vb-docs" class="view-btn" onclick="setView('docs')">JSON Documents</button>
        </div>
        <button class="btn" onclick="location.reload()">↻ Refresh</button>
        <button class="btn" onclick="exportJson()">⬇ Export JSON</button>
      </div>
    </div>

    <div class="stats">
      <div class="stat"><small>Total Documents</small><b id="st-total">0</b></div>
      <div class="stat indigo"><small>Registered Users</small><b id="st-users">0</b></div>
      <div class="stat amber"><small>Studio Analyses</small><b id="st-studio">0</b></div>
      <div class="stat cyan"><small>Database Engine</small><b style="font-size:14px;margin-top:8px;color:#67e8f9;">SQLite WAL</b></div>
    </div>

    <div id="content"></div>
  </main>

<script>
const DATA = {payload_json};
let activeCol = 'analyses';
let activeView = 'table';

document.getElementById('cnt-analyses').textContent = DATA.analyses.length;
document.getElementById('cnt-users').textContent = DATA.users.length;
document.getElementById('st-users').textContent = DATA.users.length;
document.getElementById('st-studio').textContent = DATA.analyses.filter(a => a.source_type !== 'stream').length;

function esc(s) {{ return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }}
function selectCol(c) {{
  activeCol = c;
  document.getElementById('nav-analyses').classList.toggle('active', c === 'analyses');
  document.getElementById('nav-users').classList.toggle('active', c === 'users');
  document.getElementById('col-heading').textContent = 'vaaksetu_records.' + c;
  render();
}}
function setView(v) {{
  activeView = v;
  document.getElementById('vb-table').classList.toggle('active', v === 'table');
  document.getElementById('vb-docs').classList.toggle('active', v === 'docs');
  render();
}}
function sentBadge(s) {{
  const cls = s === 'Positive' ? 'b-green' : s === 'Negative' ? 'b-red' : s === 'Mixed-Feelings' ? 'b-amber' : 'b-indigo';
  return `<span class="badge ${{cls}}">${{esc(s)}}</span>`;
}}
function offBadge(o) {{
  return `<span class="badge ${{o === 'Offensive' ? 'b-red' : 'b-green'}}">${{esc(o)}}</span>`;
}}
function syntaxJson(obj) {{
  return esc(JSON.stringify(obj, null, 2))
    .replace(/"([^"]+)":/g, '<span class="jk">"$1"</span>:')
    .replace(/: "([^"]*)"/g, ': <span class="js">"$1"</span>')
    .replace(/: (-?\\d+\\.?\\d*)/g, ': <span class="jn">$1</span>');
}}
function exportJson() {{
  const blob = new Blob([JSON.stringify(DATA[activeCol], null, 2)], {{type:'application/json'}});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = activeCol + '.json'; a.click();
}}
function render() {{
  const q = document.getElementById('q').value.trim().toLowerCase();
  const rows = DATA[activeCol].filter(r => !q || JSON.stringify(r).toLowerCase().includes(q));
  document.getElementById('st-total').textContent = rows.length;
  const root = document.getElementById('content');
  if (!rows.length) {{
    root.innerHTML = '<div class="doc-card">No matching documents in collection.</div>';
    return;
  }}
  if (activeView === 'docs') {{
    root.innerHTML = '<div class="docs">' + rows.map(r => `<pre class="doc-card">${{syntaxJson(r)}}</pre>`).join('') + '</div>';
    return;
  }}
  if (activeCol === 'users') {{
    root.innerHTML = `<div class="table-wrap"><table><thead><tr><th>_id</th><th>full_name</th><th>email</th><th>created_at</th></tr></thead><tbody>` +
      rows.map(u => `<tr><td><span class="badge b-cyan">#${{u.id}}</span></td><td><b>${{esc(u.full_name)}}</b></td><td>${{esc(u.email)}}</td><td>${{esc(u.created_at)}}</td></tr>`).join('') +
      '</tbody></table></div>';
    return;
  }}
  root.innerHTML = `<div class="table-wrap"><table><thead><tr><th>_id</th><th>user_email</th><th>source</th><th>lang</th><th>original_text</th><th>sentiment</th><th>offensive</th><th>emotion</th><th>latency</th></tr></thead><tbody>` +
    rows.map(r => `<tr>
      <td><span class="badge b-cyan">#${{r.id}}</span></td>
      <td>${{esc(r.user_email)}}</td>
      <td><span class="badge b-indigo">${{esc(r.source_type)}}</span></td>
      <td><span class="badge b-amber">${{esc(r.detected_language)}}</span></td>
      <td style="max-width:260px;"><b>${{esc(r.original_text)}}</b></td>
      <td>${{sentBadge(r.sentiment_label)}} <small style="color:#94a3b8;">${{Math.round(r.sentiment_conf*100)}}%</small></td>
      <td>${{offBadge(r.offensive_label)}}</td>
      <td><span class="badge b-cyan">${{esc(r.emotion_label)}}</span></td>
      <td>${{r.latency_ms}} ms</td>
    </tr>`).join('') + '</tbody></table></div>';
}}
render();
</script></body></html>"""
    return HTMLResponse(page)
