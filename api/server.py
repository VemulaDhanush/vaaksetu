"""Starlette/Uvicorn REST API backend for VaakSetu."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import FileResponse, HTMLResponse, JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from vaaksetu.augmentation import IndicBackTranslator
from vaaksetu.config import (
    EMOTION_LABELS,
    FEW_SHOT_K,
    NFR_TARGETS,
    SENTIMENT_LABELS,
    SUPPORTED_LANGUAGES,
)
from vaaksetu.data import ensure_corpus_seeded, parse_uploaded_corpus
from vaaksetu.db import get_db
from vaaksetu.models import VaakSetuTrainer, get_predictor
from vaaksetu.models.benchmark import run_benchmark_and_ablation_suite
from vaaksetu.streaming import get_stream_manager

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
COOKIE_NAME = "vaaksetu_session"


def _extract_token(request: Request) -> Optional[str]:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.cookies.get(COOKIE_NAME)


def _get_current_user(request: Request) -> Optional[Dict[str, Any]]:
    token = _extract_token(request)
    if not token:
        return None
    return get_db().get_user_by_token(token)


async def serve_index(request: Request) -> HTMLResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>VaakSetu Web UI not found</h1>", status_code=404)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


async def auth_register(request: Request) -> JSONResponse:
    body = await request.json()
    full_name = str(body.get("full_name", "")).strip()
    email = str(body.get("email", "")).strip()
    password = str(body.get("password", ""))
    preferred_language = str(body.get("preferred_language", "Telugu"))
    role = str(body.get("role", "Researcher"))
    try:
        res = get_db().register_user(
            full_name=full_name,
            email=email,
            password=password,
            preferred_language=preferred_language,
            role=role,
        )
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)

    resp = JSONResponse(res, status_code=201)
    resp.set_cookie(COOKIE_NAME, res["token"], httponly=True, samesite="lax", max_age=7 * 86400)
    return resp


async def auth_login(request: Request) -> JSONResponse:
    body = await request.json()
    email = str(body.get("email", "")).strip()
    password = str(body.get("password", ""))
    try:
        res = get_db().authenticate_user(email=email, password=password)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=401)

    resp = JSONResponse(res)
    resp.set_cookie(COOKIE_NAME, res["token"], httponly=True, samesite="lax", max_age=7 * 86400)
    return resp


async def auth_logout(request: Request) -> JSONResponse:
    token = _extract_token(request)
    if token:
        get_db().logout_token(token)
    resp = JSONResponse({"status": "logged_out"})
    resp.delete_cookie(COOKIE_NAME)
    return resp


async def auth_me(request: Request) -> JSONResponse:
    user = _get_current_user(request)
    if not user:
        return JSONResponse({"authenticated": False, "user": None}, status_code=401)
    return JSONResponse({"authenticated": True, "user": user})


async def auth_update_profile(request: Request) -> JSONResponse:
    user = _get_current_user(request)
    if not user:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    body = await request.json()
    new_name = str(body.get("full_name", "")).strip()
    if not new_name:
        return JSONResponse({"error": "Field 'full_name' is required."}, status_code=400)
    updated = get_db().update_user_name(int(user["id"]), new_name)
    return JSONResponse({"user": updated})


async def health(request: Request) -> JSONResponse:
    db = get_db()
    ensure_corpus_seeded(db)
    predictor = get_predictor()
    stream = get_stream_manager()
    return JSONResponse(
        {
            "status": "ok",
            "service": "VaakSetu MTL NLP API",
            "backbone": predictor.model.backbone_name,
            "posts_analyzed": db.get_post_count(),
            "corpus_examples": db.get_corpus_summary()["total_examples"],
            "stream_status": stream.get_status(),
            "nfr_targets": NFR_TARGETS,
        }
    )


async def analyze_post(request: Request) -> JSONResponse:
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "Field 'text' is required."}, status_code=400)

    language = body.get("language")
    save = bool(body.get("save", True))
    source = str(body.get("source", "studio"))
    input_mode = str(body.get("input_mode", "text"))
    user = _get_current_user(request)

    predictor = get_predictor()
    result = predictor.predict(text, language=language)
    result["source"] = source
    result["input_mode"] = input_mode
    result["user_id"] = int(user["id"]) if user else None
    result["created_at"] = datetime.now(timezone.utc).isoformat()

    if save:
        db = get_db()
        result["id"] = db.save_analyzed_post(result)

    return JSONResponse(result)


async def analyze_batch(request: Request) -> JSONResponse:
    body = await request.json()
    items = body.get("items", [])
    if not isinstance(items, list) or not items:
        return JSONResponse({"error": "Field 'items' must be a non-empty list."}, status_code=400)

    predictor = get_predictor()
    db = get_db()
    save = bool(body.get("save", True))
    results: List[Dict[str, Any]] = []
    for item in items[:500]:
        if isinstance(item, str):
            text, lang = item, None
        else:
            text = str(item.get("text", "")).strip()
            lang = item.get("language")
        if not text:
            continue
        res = predictor.predict(text, language=lang)
        res["source"] = "batch_api"
        res["created_at"] = datetime.now(timezone.utc).isoformat()
        if save:
            res["id"] = db.save_analyzed_post(res)
        results.append(res)

    return JSONResponse({"count": len(results), "results": results})


async def get_analytics(request: Request) -> JSONResponse:
    language = request.query_params.get("language", "All")
    scope = request.query_params.get("scope", "all")
    timeframe = request.query_params.get("timeframe", "all")
    limit = int(request.query_params.get("limit", "250"))
    db = get_db()

    user = _get_current_user(request) if scope == "user" else None
    if scope == "user" and not user:
        return JSONResponse({"error": "Authentication required for user scope."}, status_code=401)

    posts = db.get_analyzed_posts(
        language=language,
        user_id=int(user["id"]) if user else None,
        limit=limit,
    )
    if timeframe in ("1h", "today"):
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(hours=1) if timeframe == "1h" else now.replace(hour=0, minute=0, second=0, microsecond=0)
        cutoff_iso = cutoff.isoformat()
        posts = [p for p in posts if str(p["created_at"]) >= cutoff_iso]

    sent_counts = Counter(p["sentiment_label"] for p in posts)
    emo_counts = Counter(p["emotion_label"] for p in posts)
    lang_counts = Counter(p["language"] for p in posts)
    offensive_count = sum(1 for p in posts if p["offensive_label"] == "Offensive")
    avg_latency = (
        round(sum(p["latency_ms"] for p in posts) / len(posts), 2) if posts else 0.0
    )

    buckets: Dict[str, List[int]] = defaultdict(list)
    for p in reversed(posts):
        ts = str(p["created_at"])[:16].replace("T", " ")
        buckets[ts].append(1 if p["offensive_label"] == "Offensive" else 0)

    offensive_series = [
        {
            "timestamp": ts,
            "offensive_rate_pct": round((sum(vals) / len(vals)) * 100.0, 2),
            "post_count": len(vals),
        }
        for ts, vals in buckets.items()
    ]

    return JSONResponse(
        {
            "language": language,
            "total_posts": len(posts),
            "offensive_count": offensive_count,
            "offensive_rate_pct": round((offensive_count / len(posts)) * 100.0, 2) if posts else 0.0,
            "avg_latency_ms": avg_latency,
            "language_counts": {lang: lang_counts.get(lang, 0) for lang in SUPPORTED_LANGUAGES},
            "sentiment_distribution": {lbl: sent_counts.get(lbl, 0) for lbl in SENTIMENT_LABELS},
            "emotion_distribution": {lbl: emo_counts.get(lbl, 0) for lbl in EMOTION_LABELS},
            "offensive_time_series": offensive_series,
            "recent_posts": posts[:50],
        }
    )


async def get_history(request: Request) -> JSONResponse:
    user = _get_current_user(request)
    if not user:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    language = request.query_params.get("language", "All")
    search = request.query_params.get("search", "")
    limit = int(request.query_params.get("limit", "150"))
    posts = get_db().get_analyzed_posts(
        language=language,
        user_id=int(user["id"]),
        search=search,
        limit=limit,
    )
    return JSONResponse({"count": len(posts), "posts": posts})


async def delete_history_item(request: Request) -> JSONResponse:
    user = _get_current_user(request)
    if not user:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    post_id = int(request.path_params["post_id"])
    deleted = get_db().delete_analyzed_post(post_id=post_id, user_id=int(user["id"]))
    return JSONResponse({"deleted": deleted, "id": post_id})


async def clear_history(request: Request) -> JSONResponse:
    user = _get_current_user(request)
    if not user:
        return JSONResponse({"error": "Authentication required."}, status_code=401)
    removed = get_db().clear_user_history(int(user["id"]))
    return JSONResponse({"cleared": removed})


async def stream_start(request: Request) -> JSONResponse:
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    languages = body.get("languages")
    keywords = body.get("keywords")
    bearer_token = body.get("bearer_token")
    tpm = int(body.get("tweets_per_minute", 60))
    status = get_stream_manager().start(
        languages=languages,
        keywords=keywords,
        bearer_token=bearer_token,
        tweets_per_minute=tpm,
    )
    return JSONResponse(status)


async def stream_stop(request: Request) -> JSONResponse:
    return JSONResponse(get_stream_manager().stop())


async def stream_status(request: Request) -> JSONResponse:
    return JSONResponse(get_stream_manager().get_status())


async def stream_tick(request: Request) -> JSONResponse:
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    count = min(50, max(1, int(body.get("count", 6))))
    languages = body.get("languages")
    keywords = body.get("keywords")
    ingested = get_stream_manager().ingest_batch(
        count=count, languages=languages, keywords=keywords
    )
    return JSONResponse({"ingested": len(ingested), "posts": ingested})


async def corpus_stats(request: Request) -> JSONResponse:
    db = get_db()
    ensure_corpus_seeded(db)
    return JSONResponse(db.get_corpus_summary())


async def corpus_upload(request: Request) -> JSONResponse:
    db = get_db()
    content_type = request.headers.get("content-type", "")
    dataset_name = "CustomUpload"

    if "multipart/form-data" in content_type:
        form = await request.form()
        upload = form.get("file")
        dataset_name = str(form.get("dataset_name") or "CustomUpload")
        if upload is None:
            return JSONResponse({"error": "No file uploaded."}, status_code=400)
        raw_bytes = await upload.read()
        filename = getattr(upload, "filename", "upload.csv") or "upload.csv"
        rows = parse_uploaded_corpus(raw_bytes, filename, dataset_name=dataset_name)
    else:
        body = await request.json()
        dataset_name = str(body.get("dataset_name") or "CustomUpload")
        raw_text = body.get("content", "")
        filename = str(body.get("filename", "upload.jsonl"))
        rows = parse_uploaded_corpus(raw_text.encode("utf-8"), filename, dataset_name=dataset_name)

    inserted = db.insert_corpus_examples(rows)
    return JSONResponse(
        {
            "parsed": len(rows),
            "inserted": inserted,
            "summary": db.get_corpus_summary(),
        }
    )


async def augment_corpus(request: Request) -> JSONResponse:
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    langs = tuple(body.get("languages") or ("Kannada", "Malayalam"))
    multiplier = int(body.get("multiplier", 2))

    db = get_db()
    ensure_corpus_seeded(db)
    base_train = db.get_corpus_examples(split="train", include_augmented=False, limit=5000)
    bt = IndicBackTranslator()
    synthetic = bt.augment_low_resource(base_train, target_languages=langs, multiplier=multiplier)
    inserted = db.insert_corpus_examples(synthetic)
    return JSONResponse(
        {
            "generated": len(synthetic),
            "inserted": inserted,
            "target_languages": list(langs),
            "excluded_from_eval": True,
        }
    )


async def get_benchmarks(request: Request) -> JSONResponse:
    db = get_db()
    runs = db.get_experiment_runs()
    return JSONResponse({"count": len(runs), "runs": runs})


async def run_benchmarks(request: Request) -> JSONResponse:
    db = get_db()
    runs = run_benchmark_and_ablation_suite(db, reset_existing=True)
    return JSONResponse({"count": len(runs), "runs": runs})


async def run_cross_lingual(request: Request) -> JSONResponse:
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    target_lang = str(body.get("target_language", "Kannada"))
    if target_lang not in ("Kannada", "Malayalam", "Tamil"):
        target_lang = "Kannada"
    db = get_db()
    ensure_corpus_seeded(db)
    te_train = db.get_corpus_examples(language="Telugu", split="train", include_augmented=False)
    tgt_train = db.get_corpus_examples(language=target_lang, split="train", include_augmented=False)
    tgt_test = db.get_corpus_examples(language=target_lang, split="test", include_augmented=False)
    trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased")
    res = trainer.evaluate_cross_lingual_transfer(
        te_train, tgt_train, tgt_test, target_language=target_lang, few_shot_k=FEW_SHOT_K
    )
    return JSONResponse(res)


async def train_mtl_endpoint(request: Request) -> JSONResponse:
    body = await request.json() if request.headers.get("content-type", "").startswith("application/json") else {}
    alpha = float(body.get("alpha", 1.0))
    beta = float(body.get("beta", 0.9))
    gamma = float(body.get("gamma", 1.1))
    use_gradnorm = bool(body.get("use_gradnorm", True))
    epochs = min(30, max(6, int(body.get("epochs", 14))))
    backbone = str(body.get("backbone", "google/muril-base-cased"))

    db = get_db()
    ensure_corpus_seeded(db)
    train_rows = db.get_corpus_examples(split="train", include_augmented=True, limit=5000)
    test_rows = db.get_corpus_examples(split="test", include_augmented=False, limit=5000)
    trainer = VaakSetuTrainer(backbone_name=backbone)
    model, hist = trainer.train_model(
        train_rows,
        epochs=epochs,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        use_gradnorm=use_gradnorm,
    )
    metrics = trainer.evaluate(model, test_rows)
    get_predictor().reload_model(model)
    return JSONResponse({"metrics": metrics, "history": hist})


def create_app() -> Starlette:
    WEB_DIR.mkdir(parents=True, exist_ok=True)
    routes = [
        Route("/", serve_index, methods=["GET"]),
        Route("/health", health, methods=["GET"]),
        Route("/api/auth/register", auth_register, methods=["POST"]),
        Route("/api/auth/login", auth_login, methods=["POST"]),
        Route("/api/auth/logout", auth_logout, methods=["POST"]),
        Route("/api/auth/me", auth_me, methods=["GET"]),
        Route("/api/auth/profile", auth_update_profile, methods=["PATCH"]),
        Route("/api/analyze", analyze_post, methods=["POST"]),
        Route("/api/analyze/batch", analyze_batch, methods=["POST"]),
        Route("/api/analytics", get_analytics, methods=["GET"]),
        Route("/api/history", get_history, methods=["GET"]),
        Route("/api/history", clear_history, methods=["DELETE"]),
        Route("/api/history/{post_id:int}", delete_history_item, methods=["DELETE"]),
        Route("/api/stream/start", stream_start, methods=["POST"]),
        Route("/api/stream/stop", stream_stop, methods=["POST"]),
        Route("/api/stream/status", stream_status, methods=["GET"]),
        Route("/api/stream/tick", stream_tick, methods=["POST"]),
        Route("/api/corpus/stats", corpus_stats, methods=["GET"]),
        Route("/api/corpus/upload", corpus_upload, methods=["POST"]),
        Route("/api/augment", augment_corpus, methods=["POST"]),
        Route("/api/benchmarks", get_benchmarks, methods=["GET"]),
        Route("/api/benchmarks/run", run_benchmarks, methods=["POST"]),
        Route("/api/cross-lingual", run_cross_lingual, methods=["POST"]),
        Route("/api/train", train_mtl_endpoint, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=str(WEB_DIR)), name="static"),
    ]
    middleware = [
        Middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["*"],
            allow_headers=["*"],
        )
    ]
    return Starlette(routes=routes, middleware=middleware)


app = create_app()
