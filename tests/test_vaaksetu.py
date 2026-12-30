"""End-to-end test suite for VaakSetu covering FR-01 through FR-07 and NFRs."""

from __future__ import annotations

from pathlib import Path

import pytest
from starlette.testclient import TestClient

from api.server import create_app
from vaaksetu.augmentation import IndicBackTranslator
from vaaksetu.config import (
    EMOTION_LABELS,
    MAX_SEQ_LENGTH,
    OFFENSIVE_LABELS,
    SENTIMENT_LABELS,
)
from vaaksetu.data import ensure_corpus_seeded, get_curated_corpus, parse_uploaded_corpus
from vaaksetu.db import VaakSetuDB
from vaaksetu.models import VaakSetuPredictor, VaakSetuTrainer
from vaaksetu.preprocessing import DravidianTransliterator, ScriptDetector, VaakSetuTokenizer
from vaaksetu.streaming import LiveStreamManager


def test_script_detector_and_transliteration():
    detector = ScriptDetector()
    te_native = detector.analyze("ఈ సినిమా చాలా బాగుంది!")
    assert te_native.primary_script == "Telugu"
    assert te_native.detected_language_hint == "Telugu"

    roman_mixed = detector.analyze("Ee movie chala bagundi bro!")
    assert roman_mixed.primary_script == "Roman"
    assert roman_mixed.is_code_mixed is True
    assert roman_mixed.detected_language_hint == "Telugu"

    trans = DravidianTransliterator()
    out_te = trans.transliterate("Ee movie chala bagundi", target_language="Telugu")
    assert "బాగుంది" in str(out_te["transliterated_text"])

    out_ta = trans.transliterate("Semma padam machan", target_language="Tamil")
    assert "செம்ம" in str(out_ta["transliterated_text"])


def test_tokenizer_respects_max_length_128():
    tokenizer = VaakSetuTokenizer()
    long_text = " ".join(["bagundi"] * 200)
    enc = tokenizer.tokenize_with_alignment(long_text)
    assert enc["input_ids"].shape == (1, MAX_SEQ_LENGTH)
    assert enc["attention_mask"].shape == (1, MAX_SEQ_LENGTH)
    assert len(enc["tokens"]) <= MAX_SEQ_LENGTH


def test_predictor_single_post_and_latency_sla():
    predictor = VaakSetuPredictor()
    res = predictor.predict("Ee movie chala bagundi bro, super music!", language="Telugu")
    assert res["language"] == "Telugu"
    assert res["sentiment_label"] in SENTIMENT_LABELS
    assert res["offensive_label"] in OFFENSIVE_LABELS
    assert res["emotion_label"] in EMOTION_LABELS
    assert len(res["tokens"]) == len(res["attention_weights"])
    assert abs(sum(res["attention_weights"]) - 1.0) < 1e-2
    # NFR: Single post classification < 500 ms
    assert res["latency_ms"] < 500.0


def test_real_world_negation_anger_and_offensive_calibration():
    predictor = VaakSetuPredictor()

    pos = predictor.predict("Hey bagunnava?")
    assert pos["sentiment_label"] == "Positive"
    assert pos["offensive_label"] == "Not Offensive"
    assert pos["emotion_label"] == "Joy"

    neg_anger = predictor.predict("Chala kopam ga undi nee meeda")
    assert neg_anger["sentiment_label"] == "Negative"
    assert neg_anger["offensive_label"] == "Not Offensive"
    assert neg_anger["emotion_label"] == "Anger"

    neg_complaint = predictor.predict("I hate this service, worst app ever")
    assert neg_complaint["sentiment_label"] == "Negative"
    assert neg_complaint["offensive_label"] == "Not Offensive"
    assert neg_complaint["emotion_label"] == "Anger"

    neg_flipped = predictor.predict("Nalla illa romba mosam")
    assert neg_flipped["sentiment_label"] == "Negative"
    assert neg_flipped["offensive_label"] == "Not Offensive"

    fear_case = predictor.predict("Naku chala bhayam vesthundi")
    assert fear_case["sentiment_label"] == "Negative"
    assert fear_case["emotion_label"] == "Fear"

    off_case = predictor.predict("Nuvvu pedda idiot, chetta fellow")
    assert off_case["sentiment_label"] == "Negative"
    assert off_case["offensive_label"] == "Offensive"
    assert off_case["emotion_label"] == "Anger"

    native_bday = predictor.predict("రేపు నా బర్త్ డే ఉంది")
    assert native_bday["language"] == "Telugu"
    assert native_bday["sentiment_label"] == "Positive"
    assert native_bday["offensive_label"] == "Not Offensive"
    assert native_bday["emotion_label"] == "Joy"

    joy_prose = predictor.predict("Today is a fresh start full of small, bright moments.")
    assert joy_prose["sentiment_label"] == "Positive"
    assert joy_prose["offensive_label"] == "Not Offensive"
    assert joy_prose["emotion_label"] == "Joy"


def test_back_translation_2x_and_excluded_from_eval(tmp_path: Path):
    db = VaakSetuDB(tmp_path / "test_aug.db")
    ensure_corpus_seeded(db)
    train_rows = db.get_corpus_examples(split="train", include_augmented=False, limit=5000)
    kn_ml_train = [r for r in train_rows if r["language"] in ("Kannada", "Malayalam")]

    bt = IndicBackTranslator()
    synth = bt.augment_low_resource(
        train_rows, target_languages=("Kannada", "Malayalam"), multiplier=2
    )
    assert len(synth) == 2 * len(kn_ml_train)
    assert all(r["is_augmented"] is True for r in synth)
    assert all(r["split"] == "train" for r in synth)

    db.insert_corpus_examples(synth)
    val_rows = db.get_corpus_examples(split="val", include_augmented=True, limit=5000)
    test_rows = db.get_corpus_examples(split="test", include_augmented=True, limit=5000)
    assert all(r["is_augmented"] == 0 for r in val_rows)
    assert all(r["is_augmented"] == 0 for r in test_rows)


def test_mtl_training_macro_f1_and_cross_lingual():
    corpus = get_curated_corpus()
    train_rows = [r for r in corpus if r["split"] == "train"]
    test_rows = [r for r in corpus if r["split"] == "test"]

    trainer = VaakSetuTrainer()
    model, hist = trainer.train_model(train_rows, epochs=22, use_gradnorm=True)
    assert len(hist["loss_history"]) == 22

    metrics = trainer.evaluate(model, test_rows)
    # NFR Accuracy targets: Sentiment Macro-F1 > 0.65, Emotion Macro-F1 > 0.55
    assert metrics["sentiment_macro_f1"] > 0.65
    assert metrics["emotion_macro_f1"] > 0.55

    te_train = [r for r in train_rows if r["language"] == "Telugu"]
    kn_train = [r for r in train_rows if r["language"] == "Kannada"]
    kn_test = [r for r in test_rows if r["language"] == "Kannada"]
    xl = trainer.evaluate_cross_lingual_transfer(
        te_train, kn_train, kn_test, target_language="Kannada", few_shot_k=32
    )
    assert xl["few_shot_examples_used"] <= 32
    assert "zero_shot" in xl and "few_shot_32" in xl


def test_corpus_csv_upload_and_stream_manager(tmp_path: Path):
    db = VaakSetuDB(tmp_path / "test_stream.db")
    csv_bytes = (
        b"language,text,sentiment_label,offensive_label,emotion_label,split\n"
        b"Telugu,Super cinema bagundi!,Positive,Not Offensive,Joy,train\n"
        b"Tamil,Waste troll account kevalam!,Negative,Offensive,Anger,test\n"
    )
    parsed = parse_uploaded_corpus(csv_bytes, "sample.csv", dataset_name="UnitUpload")
    assert len(parsed) == 2
    inserted = db.insert_corpus_examples(parsed)
    assert inserted == 2

    predictor = VaakSetuPredictor()
    stream_mgr = LiveStreamManager(db=db, predictor=predictor)
    ingested = stream_mgr.ingest_batch(count=4, languages=["Telugu", "Tamil"])
    assert len(ingested) == 4
    assert db.get_post_count() == 4


def test_rest_api_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import api.server as api_server

    test_db = VaakSetuDB(tmp_path / "test_api.db")
    monkeypatch.setattr(api_server, "get_db", lambda: test_db)
    test_stream = LiveStreamManager(db=test_db, predictor=VaakSetuPredictor())
    monkeypatch.setattr(api_server, "get_stream_manager", lambda: test_stream)

    client = TestClient(create_app())
    resp_health = client.get("/health")
    assert resp_health.status_code == 200
    assert resp_health.json()["status"] == "ok"

    resp_analyze = client.post(
        "/api/analyze",
        json={"text": "Adipoli padam machane, super santhosham!", "language": "Malayalam"},
    )
    assert resp_analyze.status_code == 200
    data = resp_analyze.json()
    assert data["language"] == "Malayalam"
    assert data["sentiment_label"] in SENTIMENT_LABELS

    resp_tick = client.post("/api/stream/tick", json={"count": 3, "languages": ["Telugu"]})
    assert resp_tick.status_code == 200
    assert resp_tick.json()["ingested"] == 3

    resp_analytics = client.get("/api/analytics?language=All")
    assert resp_analytics.status_code == 200
    assert resp_analytics.json()["total_posts"] == 4


def test_auth_registration_login_and_scoped_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    import api.server as api_server

    test_db = VaakSetuDB(tmp_path / "test_auth.db")
    monkeypatch.setattr(api_server, "get_db", lambda: test_db)
    test_stream = LiveStreamManager(db=test_db, predictor=VaakSetuPredictor())
    monkeypatch.setattr(api_server, "get_stream_manager", lambda: test_stream)

    client = TestClient(create_app())

    # Verify web SPA & static assets are served
    assert client.get("/").status_code == 200
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    # Register user
    reg = client.post(
        "/api/auth/register",
        json={
            "full_name": "Dhanush",
            "email": "dhanush@gmail.com",
            "password": "secret123",
            "preferred_language": "Telugu",
        },
    )
    assert reg.status_code == 201
    assert reg.json()["user"]["full_name"] == "Dhanush"

    # Analyze while signed in -> scoped to user history
    an = client.post(
        "/api/analyze",
        json={"text": "hey bagunava", "language": "Telugu", "input_mode": "text"},
    )
    assert an.status_code == 200
    post_id = an.json()["id"]

    hist = client.get("/api/history")
    assert hist.status_code == 200
    assert hist.json()["count"] == 1
    assert hist.json()["posts"][0]["original_text"] == "hey bagunava"

    # Update profile name
    prof = client.patch("/api/auth/profile", json={"full_name": "Dhanush K"})
    assert prof.status_code == 200
    assert prof.json()["user"]["full_name"] == "Dhanush K"

    # Delete history item & logout
    del_res = client.delete(f"/api/history/{post_id}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True
    assert client.get("/api/history").json()["count"] == 0

    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").status_code == 401

    # Re-login
    login = client.post(
        "/api/auth/login",
        json={"email": "dhanush@gmail.com", "password": "secret123"},
    )
    assert login.status_code == 200
    assert login.json()["user"]["full_name"] == "Dhanush K"


def test_fastapi_records_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient as FastAPITestClient
    import backend.main as backend_main
    from backend.database import RecordsDatabase

    test_records_db = RecordsDatabase(tmp_path / "vaaksetu_records_test.db")
    monkeypatch.setattr(backend_main, "get_records_db", lambda: test_records_db)

    client = FastAPITestClient(backend_main.app)
    assert client.get("/health").status_code == 200

    r_reg = client.post(
        "/api/register",
        json={"full_name": "Dhanush", "email": "dhanush@test.com", "password": "pass123"},
    )
    assert r_reg.status_code == 200
    assert r_reg.json()["user"]["name"] == "Dhanush"

    r_login = client.post(
        "/api/login",
        json={"email": "dhanush@test.com", "password": "pass123"},
    )
    assert r_login.status_code == 200

    r_name = client.patch(
        "/api/user/name",
        json={"email": "dhanush@test.com", "full_name": "Dhanush Reddy"},
    )
    assert r_name.status_code == 200
    assert r_name.json()["user"]["name"] == "Dhanush Reddy"

    r_ana = client.post(
        "/api/analyze",
        json={
            "user_email": "dhanush@test.com",
            "text": "hey bagunava",
            "source_type": "text",
            "language_hint": "auto",
            "backbone": "muril",
        },
    )
    assert r_ana.status_code == 200
    rec = r_ana.json()
    assert rec["detected_language"] == "te"
    assert rec["sentiment_label"] in SENTIMENT_LABELS

    r_list = client.get("/api/analyses/dhanush@test.com")
    assert r_list.status_code == 200
    assert r_list.json()["count"] == 1

    # Stream classifications must never be stored in SQLite
    r_stream = client.post(
        "/api/analyze",
        json={
            "user_email": "dhanush@test.com",
            "text": "Semma song machan!",
            "source_type": "stream",
            "save": True,
        },
    )
    assert r_stream.status_code == 200
    assert r_stream.json()["id"] is None
    assert client.get("/api/analyses/dhanush@test.com").json()["count"] == 1

    assert client.delete(f"/api/analyses/{rec['id']}").status_code == 200
    assert client.get("/api/analyses/dhanush@test.com").json()["count"] == 0

    # Verify /api/augment and /api/cross-lingual on isolated core DB
    test_core_db = VaakSetuDB(tmp_path / "core_test.db")
    monkeypatch.setattr(backend_main, "get_core_db", lambda: test_core_db)

    r_aug = client.post("/api/augment", json={"languages": ["Kannada", "Malayalam"], "multiplier": 2})
    assert r_aug.status_code == 200
    assert r_aug.json()["excluded_from_eval"] is True
    assert r_aug.json()["generated"] == 2 * r_aug.json()["original_count"]

    r_xl = client.post("/api/cross-lingual", json={"target_language": "Kannada"})
    assert r_xl.status_code == 200
    assert r_xl.json()["target_language"] == "Kannada"
    assert "zero_shot" in r_xl.json() and "few_shot_32" in r_xl.json()


def test_backend_nlp_engine_real_world_code_mixed():
    from backend.nlp_engine import preprocess_dravidian_text, run_mtl_inference

    def infer(text: str):
        prep = preprocess_dravidian_text(text)
        return prep, run_mtl_inference(prep)

    _, mixed = infer("nuvu nak istam kani ne attitude naku nachatle")
    assert mixed["sentiment"]["label"] == "Mixed Feelings"
    assert mixed["offensive"]["label"] == "Not Offensive"
    assert mixed["emotion"]["label"] in ("Sadness", "Anger")

    _, slur_greet = infer("hii lawde how are you")
    assert slur_greet["sentiment"]["label"] == "Negative"
    assert slur_greet["offensive"]["label"] == "Offensive"
    assert slur_greet["emotion"]["label"] == "Anger"

    _, slur_happy = infer("hii lawde how are you iam happy")
    assert slur_happy["offensive"]["label"] == "Offensive"
    assert slur_happy["sentiment"]["label"] in ("Mixed Feelings", "Negative")

    _, slur_only = infer("lawde")
    assert slur_only["sentiment"]["label"] == "Negative"
    assert slur_only["offensive"]["label"] == "Offensive"
    assert slur_only["emotion"]["label"] == "Anger"

    _, neg_act = infer("repu nenu college ki vellaltledhu")
    assert neg_act["offensive"]["label"] == "Not Offensive"
    assert neg_act["emotion"]["label"] != "Surprise"

    _, falthu = infer("arey falthu ga")
    assert falthu["sentiment"]["label"] == "Negative"
    assert falthu["offensive"]["label"] == "Offensive"
    assert falthu["emotion"]["label"] == "Anger"

    _, kathalu = infer("arey kathalu paduthunava")
    assert kathalu["sentiment"]["label"] == "Negative"
    assert kathalu["emotion"]["label"] == "Anger"

    _, not_bad = infer("not bad at all, actually good")
    assert not_bad["sentiment"]["label"] == "Positive"
    assert not_bad["offensive"]["label"] == "Not Offensive"
    assert not_bad["emotion"]["label"] == "Joy"

    _, shock = infer("Climax twist shock ichindi wow!")
    assert shock["emotion"]["label"] == "Surprise"

    _, siggu = infer("Ee fake reviews rase vallaki siggu ledu, total waste fellows, hate spread chestunnaru!")
    assert siggu["sentiment"]["label"] == "Negative"
    assert siggu["offensive"]["label"] == "Offensive"
    assert siggu["emotion"]["label"] in ("Anger", "Disgust")

    _, arive = infer("arive illa")
    assert arive["sentiment"]["label"] == "Negative"
    assert arive["offensive"]["label"] == "Offensive"
    assert arive["emotion"]["label"] == "Anger"

    # Temperature-scaled softmax calibration + 4 core validation cases
    _, pos_joy = infer("Ee cinema chala bagundi bro, BGM and climax mathram next level goosebumps!")
    assert pos_joy["sentiment"]["label"] == "Positive"
    assert pos_joy["emotion"]["label"] == "Joy"
    assert abs(sum(pos_joy["sentiment"]["probabilities"].values()) - 1.0) < 1e-6
    assert abs(sum(pos_joy["emotion"]["probabilities"].values()) - 1.0) < 1e-6
    assert 0.45 <= pos_joy["sentiment"]["confidence"] <= 0.96

    _, mixed_mv = infer("Ee movie interval bang chala bagundi bro, kaani second half koncham slow ga undi.")
    assert mixed_mv["sentiment"]["label"] == "Mixed Feelings"

    _, kathalu_padaku = infer("kathalu padaku")
    assert kathalu_padaku["sentiment"]["label"] == "Negative"
    assert kathalu_padaku["offensive"]["label"] == "Offensive"
    assert kathalu_padaku["emotion"]["label"] == "Anger"

    _, neutral_rel = infer("Cinema release date next Friday ani official announcement vachindi.")
    assert neutral_rel["sentiment"]["label"] == "Neutral"
    assert neutral_rel["offensive"]["label"] == "Not Offensive"

    # Telugu loanwords in native script + Not Offensive product complaints + Sadness accuracy
    prep_happy, te_happy = infer("రేపు కాలేజ్ హాలిడేస్ హ్యాపీ నేను")
    assert prep_happy["detected_language"] == "te"
    assert te_happy["sentiment"]["label"] == "Positive"
    assert te_happy["offensive"]["label"] == "Not Offensive"
    assert te_happy["emotion"]["label"] == "Joy"

    _, complaint = infer("Traffic problem tumba worst agide guru")
    assert complaint["sentiment"]["label"] == "Negative"
    assert complaint["offensive"]["label"] == "Not Offensive"

    _, app_complaint = infer("I hate this service, worst app ever")
    assert app_complaint["sentiment"]["label"] == "Negative"
    assert app_complaint["offensive"]["label"] == "Not Offensive"
    assert app_complaint["emotion"]["label"] == "Anger"

    _, sad_exam = infer("naku chala badha ga undi, exam fail ayya")
    assert sad_exam["sentiment"]["label"] == "Negative"
    assert sad_exam["offensive"]["label"] == "Not Offensive"
    assert sad_exam["emotion"]["label"] == "Sadness"

    _, te_slang = infer("నీ అక్క")
    assert te_slang["offensive"]["label"] == "Offensive"
    assert te_slang["emotion"]["label"] == "Anger"

    _, cheppu = infer("cheppu thegudhi")
    assert cheppu["sentiment"]["label"] == "Negative"
    assert cheppu["offensive"]["label"] == "Offensive"
    assert cheppu["emotion"]["label"] == "Anger"

    for te_off in ("అది వేస్ట్ గా ఓవరాక్షన్ చేయకు", "రేయ్ వేస్ట్ గా", "పవన్ ఆక్సిడెంట్ చేయకు చెప్పు పగలగొడతా"):
        _, res_off = infer(te_off)
        assert res_off["sentiment"]["label"] == "Negative"
        assert res_off["offensive"]["label"] == "Offensive"
        assert res_off["emotion"]["label"] == "Anger"


def test_audio_transcribe_endpoint():
    import base64
    import io
    import wave
    from fastapi.testclient import TestClient as FastAPITestClient
    import backend.main as backend_main

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)

    wav_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    client = FastAPITestClient(backend_main.app)
    resp = client.post(
        "/api/audio/transcribe",
        json={"filename": "silence.wav", "wav_base64": wav_b64, "language_hint": "auto"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["transcript"] == ""
    assert data["duration_sec"] == 1.0
    assert data["model"] == "openai/whisper-base"

    from backend.audio_asr import (
        _collapse_repetition_loops,
        _enhance_vocals,
        _infer_lang_from_filename,
        _resolve_whisper_model_id,
    )
    import numpy as np

    assert _infer_lang_from_filename("telugu_love_song.mp3") == "te"
    assert _infer_lang_from_filename("kollywood_bgm.wav") == "ta"
    assert _infer_lang_from_filename("తెలుగు_పాట.mp3") == "te"
    assert _resolve_whisper_model_id("telugu") == "vasista22/whisper-telugu-base"
    assert _collapse_repetition_loops("హే జాగీరా హే జాగీరా హే జాగీరా బాగుంది") == "హే జాగీరా బాగుంది"
    filtered = _enhance_vocals(0.1 * np.sin(2 * np.pi * 500 * np.linspace(0, 1, 16000)).astype(np.float32))
    assert filtered.shape == (16000,) and not np.isnan(filtered).any()




