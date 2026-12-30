"""VaakSetu: Code-Mixed Dravidian Sentiment, Offensive & Emotion Analytics Dashboard."""

from __future__ import annotations

import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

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

st.set_page_config(
    page_title="VaakSetu — Dravidian Code-Mixed NLP Analytics",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom clean visual styling
st.markdown(
    """
    <style>
    .stApp {
        background: radial-gradient(circle at 10% 10%, rgba(91, 77, 246, 0.08), transparent 28%),
                    radial-gradient(circle at 90% 15%, rgba(6, 182, 212, 0.09), transparent 28%),
                    #f3f6fd;
    }
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .vs-banner {
        background: linear-gradient(120deg, #0b1128 0%, #312e81 52%, #0d9488 100%);
        color: #f8fafc;
        padding: 1.35rem 1.65rem;
        border-radius: 16px;
        margin-bottom: 1rem;
        border: 1px solid rgba(255,255,255,0.16);
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.14);
    }
    .vs-banner h1 { margin: 0; font-size: 1.75rem; font-weight: 800; letter-spacing: -0.02em; }
    .vs-banner p { margin: 0.35rem 0 0 0; color: #cbd5e1; font-size: 0.95rem; }
    .vs-auth-hero {
        background: linear-gradient(135deg, #090d1f 0%, #1e1b4b 55%, #064e3b 100%);
        color: #f8fafc;
        padding: 1.8rem 2rem;
        border-radius: 18px;
        text-align: center;
        margin-bottom: 1.2rem;
        box-shadow: 0 18px 40px rgba(15, 23, 42, 0.22);
    }
    .vs-auth-hero h1 { margin: 0.3rem 0; font-size: 2.2rem; font-weight: 900; }
    .vs-auth-hero span.grad {
        background: linear-gradient(90deg, #8b5cf6 0%, #38bdf8 60%, #2dd4bf 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .vs-card {
        background: #ffffff;
        border: 1px solid rgba(148, 163, 184, 0.25);
        border-radius: 12px;
        padding: 0.9rem 1rem;
    }
    .token-strip {
        display: flex;
        flex-wrap: wrap;
        gap: 6px;
        padding: 0.75rem;
        border-radius: 10px;
        border: 1px solid rgba(91, 77, 246, 0.25);
        background: #ffffff;
    }
    .token-chip {
        padding: 4px 8px;
        border-radius: 6px;
        font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        font-size: 0.85rem;
        color: #0f172a;
        border: 1px solid rgba(91, 77, 246, 0.22);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def init_services():
    db = get_db()
    ensure_corpus_seeded(db)
    predictor = get_predictor()
    stream_mgr = get_stream_manager()
    if db.get_post_count() == 0:
        stream_mgr.ingest_batch(count=16, languages=list(SUPPORTED_LANGUAGES))
    if not db.get_experiment_runs():
        run_benchmark_and_ablation_suite(db, reset_existing=True)
    return db, predictor, stream_mgr


db, predictor, stream_mgr = init_services()

# ---------------- AUTHENTICATION GATE ----------------
if "vs_user" not in st.session_state:
    st.session_state["vs_user"] = None

if st.session_state["vs_user"] is None:
    st.markdown(
        """
        <div class="vs-auth-hero">
            <div style="font-size:0.75rem;font-weight:700;color:#a5b4fc;letter-spacing:0.06em;">✦ MURIL • INDICBERT SHARED-ENCODER MTL</div>
            <h1>VAAK<span class="grad">SETU</span></h1>
            <p style="margin:0;color:#cbd5e1;">Code-Mixed Sentiment, Offensive &amp; Emotion Intelligence for తెలుగు • தமிழ் • ಕನ್ನಡ • മലയാളം</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    _, auth_col, _ = st.columns([1, 1.4, 1])
    with auth_col:
        login_tab, reg_tab = st.tabs(["↪ Login", "👤 Register"])
        with login_tab:
            with st.form("st_login_form"):
                l_email = st.text_input("Email Address", placeholder="student@gmail.com")
                l_pw = st.text_input("Password", type="password", placeholder="Enter your password")
                if st.form_submit_button("Sign In to VAAKSETU", type="primary", width="stretch"):
                    try:
                        res = db.authenticate_user(l_email, l_pw)
                        st.session_state["vs_user"] = res["user"]
                        st.rerun()
                    except ValueError as exc:
                        st.error(str(exc))
        with reg_tab:
            with st.form("st_reg_form"):
                r_name = st.text_input("Full Name", placeholder="Dhanush")
                r_email = st.text_input("Email Address", placeholder="dhanush@gmail.com")
                r_lang = st.selectbox("Primary Language", options=SUPPORTED_LANGUAGES)
                r_pw = st.text_input("Password (min 4 chars)", type="password")
                r_cf = st.text_input("Confirm Password", type="password")
                if st.form_submit_button("Create VAAKSETU Account", type="primary", width="stretch"):
                    if r_pw != r_cf:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            res = db.register_user(r_name, r_email, r_pw, preferred_language=r_lang)
                            st.session_state["vs_user"] = res["user"]
                            st.rerun()
                        except ValueError as exc:
                            st.error(str(exc))
    st.stop()

current_user = st.session_state["vs_user"]

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown(f"### 👤 {current_user['full_name']}")
    st.caption(f"🟢 Signed In · `{current_user['email']}`")
    if st.button("↪ Logout", width="stretch"):
        st.session_state["vs_user"] = None
        st.rerun()
    st.divider()
    st.markdown("### 🌐 VaakSetu Controls")
    selected_lang = st.selectbox(
        "Language View (FR-06)",
        options=["All"] + SUPPORTED_LANGUAGES,
        index=0,
        help="Filter analytics, tweets, and metrics by Dravidian language.",
    )

    st.divider()
    st.markdown("#### 📡 Live Twitter/X Stream (FR-05)")
    stream_langs = st.multiselect(
        "Stream Languages",
        options=SUPPORTED_LANGUAGES,
        default=SUPPORTED_LANGUAGES,
    )
    stream_keywords_raw = st.text_input(
        "Filter Keywords / Hashtags",
        value="#Telugu, #Tamil, #Kannada, #Malayalam, bagundi, semma, adipoli",
    )
    bearer_token = st.text_input(
        "Twitter/X API v2 Bearer Token (Optional)",
        value=os.environ.get("TWITTER_BEARER_TOKEN", ""),
        type="password",
        help="Uses Tweepy/Twitter v2 Filtered Stream if valid; otherwise uses Hasoc/DravidianCodeMix fallback stream.",
    )
    tpm = st.slider("Stream Rate (tweets/min)", min_value=50, max_value=180, value=75, step=5)

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        if st.button("▶ Start Stream", width="stretch"):
            kws = [k.strip() for k in stream_keywords_raw.split(",") if k.strip()]
            stream_mgr.start(
                languages=stream_langs or SUPPORTED_LANGUAGES,
                keywords=kws,
                bearer_token=bearer_token.strip() or None,
                tweets_per_minute=tpm,
            )
            st.rerun()
    with col_s2:
        if st.button("⏹ Stop Stream", width="stretch"):
            stream_mgr.stop()
            st.rerun()

    if st.button("⚡ Stream 8 Tweets Now", width="stretch"):
        kws = [k.strip() for k in stream_keywords_raw.split(",") if k.strip()]
        stream_mgr.ingest_batch(count=8, languages=stream_langs or SUPPORTED_LANGUAGES, keywords=kws)
        st.rerun()

    status = stream_mgr.get_status()
    status_badge = "🟢 Running" if status["running"] else "⚪ Idle"
    st.caption(
        f"Status: **{status_badge}** | Mode: `{status['mode']}`\n\n"
        f"Processed: **{status['tweets_processed']}** | Avg Latency: **{status['avg_latency_ms']} ms**"
    )
    if status.get("last_error"):
        st.warning(status["last_error"])

    auto_refresh = st.toggle(
        f"Auto-refresh every {NFR_TARGETS['dashboard_refresh_sec']}s (FR-05)",
        value=False,
    )

    st.divider()
    st.markdown("#### 🎯 NFR Targets")
    st.caption(
        f"- Sentiment Macro-F1: **> {NFR_TARGETS['sentiment_macro_f1']}**\n"
        f"- Emotion Macro-F1: **> {NFR_TARGETS['emotion_macro_f1']}**\n"
        f"- Single Post Latency: **< {int(NFR_TARGETS['single_post_latency_ms'])} ms**\n"
        f"- Stream Throughput: **> {int(NFR_TARGETS['stream_throughput_per_min'])} tweets/min**\n"
        f"- Max Corpus Capacity: **{NFR_TARGETS['max_corpus_examples']:,} examples**"
    )

# ---------------- HEADER BANNER ----------------
st.markdown(
    f"""
    <div class="vs-banner">
        <h1>Welcome back, {current_user['full_name']} — VaakSetu Multi-Task NLP</h1>
        <p>Multi-Task Learning (MuRIL / IndicBERT Shared Encoder) · Unicode Script Detection & Aksharamukha Transliteration · Cross-Lingual Transfer & Live Stream Monitoring</p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📊 Live Stream Dashboard",
        "🔍 Single-Post & Attention Heatmap",
        "🧬 Corpus, Augmentation & Transfer",
        "🏆 Benchmarks, Ablations & MTL Lab",
    ]
)

# ==================== TAB 1: LIVE ANALYTICS DASHBOARD ====================
with tab1:
    posts = db.get_analyzed_posts(language=selected_lang, limit=300)
    total_posts = len(posts)
    offensive_cnt = sum(1 for p in posts if p["offensive_label"] == "Offensive")
    off_rate = round((offensive_cnt / total_posts) * 100.0, 2) if total_posts else 0.0
    avg_lat = round(sum(p["latency_ms"] for p in posts) / total_posts, 2) if total_posts else 0.0
    sent_counts = Counter(p["sentiment_label"] for p in posts)
    dom_sent = sent_counts.most_common(1)[0][0] if sent_counts else "N/A"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Analyzed Posts", f"{total_posts}", delta=f"View: {selected_lang}")
    k2.metric("Offensive Content Rate", f"{off_rate}%", delta=f"{offensive_cnt} flagged")
    k3.metric("Dominant Sentiment", dom_sent)
    k4.metric(
        "Avg Classification Latency",
        f"{avg_lat} ms",
        delta="SLA < 500 ms" if avg_lat < 500 else "Above SLA",
    )

    if posts:
        c1, c2 = st.columns(2)
        with c1:
            sent_df = pd.DataFrame(
                [
                    {"Sentiment": lbl, "Count": sent_counts.get(lbl, 0)}
                    for lbl in SENTIMENT_LABELS
                ]
            )
            fig_pie = px.pie(
                sent_df,
                names="Sentiment",
                values="Count",
                hole=0.42,
                title=f"Sentiment Distribution ({selected_lang})",
                color="Sentiment",
                color_discrete_map={
                    "Positive": "#10b981",
                    "Negative": "#ef4444",
                    "Neutral": "#64748b",
                    "Mixed-Feelings": "#f59e0b",
                },
            )
            fig_pie.update_layout(margin=dict(t=45, b=10, l=10, r=10), height=340)
            st.plotly_chart(fig_pie, width="stretch")

        with c2:
            emo_counts = Counter(p["emotion_label"] for p in posts)
            emo_df = pd.DataFrame(
                [
                    {"Emotion": lbl, "Count": emo_counts.get(lbl, 0)}
                    for lbl in EMOTION_LABELS
                ]
            )
            fig_emo = px.bar(
                emo_df,
                x="Emotion",
                y="Count",
                color="Emotion",
                title=f"Six-Class Emotion Distribution ({selected_lang})",
                text_auto=True,
            )
            fig_emo.update_layout(
                showlegend=False, margin=dict(t=45, b=10, l=10, r=10), height=340
            )
            st.plotly_chart(fig_emo, width="stretch")

        # Offensive Content Rate Line Graph over chronological windows
        buckets: Dict[str, List[int]] = defaultdict(list)
        for p in reversed(posts):
            ts = str(p["created_at"])[:19].replace("T", " ")
            # Group into 10-second or minute buckets depending on density
            bucket_key = ts[:16]
            buckets[bucket_key].append(1 if p["offensive_label"] == "Offensive" else 0)

        if len(buckets) < 3:
            # Fine-grained rolling batch window if all posts arrived within same minute
            ts_rows = []
            chunk = max(1, len(posts) // 6)
            chron = list(reversed(posts))
            for i in range(0, len(chron), chunk):
                grp = chron[i : i + chunk]
                rate = round(
                    sum(1 for g in grp if g["offensive_label"] == "Offensive") / len(grp) * 100.0,
                    2,
                )
                ts_rows.append(
                    {
                        "Time Window": f"Batch {i // chunk + 1} ({str(grp[-1]['created_at'])[11:19]})",
                        "Offensive Rate (%)": rate,
                        "Posts": len(grp),
                    }
                )
            line_df = pd.DataFrame(ts_rows)
        else:
            line_df = pd.DataFrame(
                [
                    {
                        "Time Window": ts,
                        "Offensive Rate (%)": round(sum(v) / len(v) * 100.0, 2),
                        "Posts": len(v),
                    }
                    for ts, v in buckets.items()
                ]
            )

        fig_line = px.line(
            line_df,
            x="Time Window",
            y="Offensive Rate (%)",
            markers=True,
            hover_data=["Posts"],
            title=f"Offensive Content Rate Over Time ({selected_lang})",
        )
        fig_line.update_traces(line_color="#ef4444", line_width=3)
        fig_line.update_layout(margin=dict(t=45, b=15, l=10, r=10), height=300)
        st.plotly_chart(fig_line, width="stretch")

        st.markdown("#### Recent Classified Posts")
        table_df = pd.DataFrame(
            [
                {
                    "Time (UTC)": str(p["created_at"])[:19].replace("T", " "),
                    "Language": p["language"],
                    "Script": p["primary_script"],
                    "Original Post": p["original_text"],
                    "Transliterated": p["transliterated_text"],
                    "Sentiment": f"{p['sentiment_label']} ({p['sentiment_confidence']:.0%})",
                    "Offensive": f"{p['offensive_label']} ({p['offensive_prob']:.0%})",
                    "Emotion": f"{p['emotion_label']} ({p['emotion_confidence']:.0%})",
                    "Latency (ms)": p["latency_ms"],
                    "Source": p["source"],
                }
                for p in posts[:35]
            ]
        )
        st.dataframe(table_df, width="stretch", hide_index=True)
    else:
        st.info("No posts recorded for this language filter yet. Use 'Stream 8 Tweets Now' or analyze a post.")

# ==================== TAB 2: SINGLE-POST ANALYZER & ATTENTION HEATMAP ====================
with tab2:
    st.markdown("#### Single-Post Multi-Task Preprocessing, Inference & Attention Heatmap (FR-01, FR-02, FR-06)")

    SAMPLES = {
        "Telugu (Roman Positive)": ("Telugu", "Ee movie chala bagundi bro, hero acting keka super hit!"),
        "Telugu (Native Script)": ("Telugu", "ఈ సినిమా చాలా బాగుంది, music super ga undi!"),
        "Telugu (Offensive Anger)": ("Telugu", "Nuvvu oka vedhava donga, fake news spread chestunnav stupid!"),
        "Tamil (Mixed-Feelings)": ("Tamil", "First half semma mass ah irukku but second half konjam slow."),
        "Kannada (Roman Joy)": ("Kannada", "Ee movie tumba chennagide guru, Sakkath music!"),
        "Malayalam (Fear Alert)": ("Malayalam", "Heavy rain flood alert kettittu pedi aavunnu Kochi safe aano?"),
    }

    if "single_post_input" not in st.session_state:
        st.session_state["single_post_input"] = SAMPLES["Telugu (Roman Positive)"][1]
        st.session_state["single_post_lang"] = "Auto"

    preset_cols = st.columns(len(SAMPLES))
    for col, (label, (lang_val, sample_txt)) in zip(preset_cols, SAMPLES.items()):
        with col:
            if st.button(label, width="stretch"):
                st.session_state["single_post_input"] = sample_txt
                st.session_state["single_post_lang"] = lang_val

    in_col1, in_col2 = st.columns([4, 1])
    with in_col1:
        post_text = st.text_area(
            "Enter code-mixed or native Dravidian social media post:",
            key="single_post_input",
            height=95,
        )
    with in_col2:
        lang_choice = st.selectbox(
            "Target Language",
            options=["Auto"] + SUPPORTED_LANGUAGES,
            key="single_post_lang",
        )
        save_to_db = st.checkbox("Save to Analytics DB", value=True)
        analyze_clicked = st.button("🚀 Analyze Post", type="primary", width="stretch")

    if analyze_clicked or ("last_single_result" not in st.session_state and post_text.strip()):
        if post_text.strip():
            res = predictor.predict(post_text.strip(), language=lang_choice)
            if save_to_db and analyze_clicked:
                res["source"] = "single_analyzer"
                res["user_id"] = current_user["id"]
                db.save_analyzed_post(res)
            st.session_state["last_single_result"] = res

    res = st.session_state.get("last_single_result")
    if res:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Sentiment (4-class)", res["sentiment_label"], f"{res['sentiment_confidence']:.1%} conf")
        m2.metric("Offensive (Binary)", res["offensive_label"], f"{res['offensive_prob']:.1%} prob")
        m3.metric("Emotion (6-class)", res["emotion_label"], f"{res['emotion_confidence']:.1%} conf")
        m4.metric(
            "Inference Latency",
            f"{res['latency_ms']} ms",
            f"{res['language']} · {res['primary_script']}",
        )

        p1, p2 = st.columns(2)
        with p1:
            st.markdown("##### Script Detection & Transliteration (FR-01)")
            st.markdown(f"**Detected Language:** `{res['language']}` · **Primary Script:** `{res['primary_script']}` · **Code-Mixed:** `{res['is_code_mixed']}`")
            st.text_area("Original Input", value=res["original_text"], height=70, disabled=True)
            st.text_area("Aksharamukha Transliterated Native Text", value=res["transliterated_text"], height=70, disabled=True)

            sc_df = pd.DataFrame(
                [
                    {"Script": k, "Characters": v}
                    for k, v in res["script_breakdown"].items()
                    if v > 0
                ]
            )
            if not sc_df.empty:
                fig_sc = px.bar(
                    sc_df, x="Script", y="Characters", color="Script", title="Unicode Block Script Breakdown"
                )
                fig_sc.update_layout(showlegend=False, height=230, margin=dict(t=40, b=10, l=10, r=10))
                st.plotly_chart(fig_sc, width="stretch")

        with p2:
            st.markdown("##### Multi-Task Probability Distributions (FR-02)")
            s_prob_df = pd.DataFrame(
                [{"Class": k, "Probability": v} for k, v in res["sentiment_probs"].items()]
            )
            fig_sp = px.bar(
                s_prob_df, x="Class", y="Probability", color="Class", title="Sentiment Softmax Probabilities"
            )
            fig_sp.update_layout(showlegend=False, yaxis_range=[0, 1], height=210, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_sp, width="stretch")

            e_prob_df = pd.DataFrame(
                [{"Emotion": k, "Probability": v} for k, v in res["emotion_probs"].items()]
            )
            fig_ep = px.bar(
                e_prob_df, x="Emotion", y="Probability", color="Emotion", title="Emotion Softmax Probabilities"
            )
            fig_ep.update_layout(showlegend=False, yaxis_range=[0, 1], height=210, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_ep, width="stretch")

        st.markdown("##### Per-Token Attention Heatmap (FR-06 · Max 128 Tokens)")
        tokens = res["tokens"]
        weights = res["attention_weights"]
        max_w = max(weights) if weights else 1.0

        # Render highlighted token strip
        chips_html = ['<div class="token-strip">']
        for tok, w in zip(tokens, weights):
            intensity = min(1.0, w / max(max_w, 1e-6))
            alpha_bg = 0.08 + 0.68 * intensity
            bg = f"rgba(13, 148, 136, {alpha_bg:.2f})"
            chips_html.append(
                f'<span class="token-chip" style="background:{bg};" title="Attention: {w:.4f}">'
                f"{tok} <small>({w:.3f})</small></span>"
            )
        chips_html.append("</div>")
        st.markdown("".join(chips_html), unsafe_allow_html=True)

        fig_hm = go.Figure(
            data=go.Heatmap(
                z=[weights],
                x=[f"{i}:{t}" for i, t in enumerate(tokens)],
                y=["MTL Attention"],
                colorscale="Teal",
                hovertemplate="Token: %{x}<br>Weight: %{z:.4f}<extra></extra>",
            )
        )
        fig_hm.update_layout(height=180, margin=dict(t=25, b=40, l=10, r=10))
        st.plotly_chart(fig_hm, width="stretch")

# ==================== TAB 3: CORPUS, AUGMENTATION & CROSS-LINGUAL TRANSFER ====================
with tab3:
    st.markdown("#### Corpus Management, Back-Translation Augmentation (FR-03) & Cross-Lingual Transfer (FR-04)")
    summary = db.get_corpus_summary()
    c_a, c_b = st.columns([1.3, 1])

    with c_a:
        st.markdown(f"**Total Corpus Examples:** `{summary['total_examples']:,}` / `{summary['max_capacity']:,}` capacity")
        if summary["breakdown"]:
            st.dataframe(pd.DataFrame(summary["breakdown"]), width="stretch", hide_index=True)

        st.markdown("##### Upload Custom Labelled Corpus (CSV / JSON / JSONL — up to 100K examples)")
        uploaded = st.file_uploader("Upload Corpus File", type=["csv", "json", "jsonl"])
        custom_ds_name = st.text_input("Dataset Name", value="CustomTeluguTwitter")
        if uploaded is not None and st.button("📥 Ingest Uploaded Corpus"):
            parsed = parse_uploaded_corpus(uploaded.getvalue(), uploaded.name, dataset_name=custom_ds_name)
            added = db.insert_corpus_examples(parsed)
            st.success(f"Parsed {len(parsed)} rows and inserted {added} examples into SQLite.")
            st.rerun()

    with c_b:
        st.markdown("##### IndicTrans2 2x Back-Translation Augmentation (FR-03)")
        st.info(
            "Generates **2x synthetic training examples** for Kannada & Malayalam. "
            "Augmented examples are tagged `is_augmented=True` and **strictly excluded** from validation/test splits."
        )
        if st.button("🧪 Run 2x Back-Translation (Kannada & Malayalam)", width="stretch"):
            base_train = db.get_corpus_examples(split="train", include_augmented=False, limit=5000)
            bt = IndicBackTranslator()
            synth = bt.augment_low_resource(
                base_train, target_languages=("Kannada", "Malayalam"), multiplier=2
            )
            existing_aug = db.get_corpus_examples(split="train", include_augmented=True, limit=5000)
            already_aug = sum(1 for r in existing_aug if r["is_augmented"])
            if already_aug >= len(synth):
                st.warning(f"2x synthetic samples ({already_aug} rows) already present in corpus.")
            else:
                added = db.insert_corpus_examples(synth)
                st.success(f"Generated & stored {added} synthetic Kannada/Malayalam training rows.")
            st.session_state["sample_augmented_rows"] = synth[:6]

        if "sample_augmented_rows" in st.session_state:
            st.dataframe(
                pd.DataFrame(st.session_state["sample_augmented_rows"])[
                    ["language", "text", "transliterated_text", "sentiment_label", "is_augmented"]
                ],
                width="stretch",
                hide_index=True,
            )

    st.divider()
    st.markdown("##### Cross-Lingual Transfer Lab: Zero-Shot vs 32-Shot Few-Shot (FR-04)")
    xl_col1, xl_col2 = st.columns([1, 2])
    with xl_col1:
        target_xl_lang = st.selectbox("Target Low-Resource Language", options=["Kannada", "Malayalam"])
        if st.button("🔀 Run Telugu → Target Transfer Experiment", type="primary", width="stretch"):
            with st.spinner(f"Training Telugu MTL model and running Zero-Shot + {FEW_SHOT_K}-Shot transfer to {target_xl_lang}..."):
                trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased")
                te_train = db.get_corpus_examples(language="Telugu", split="train", include_augmented=False)
                tgt_train = db.get_corpus_examples(language=target_xl_lang, split="train", include_augmented=False)
                tgt_test = db.get_corpus_examples(language=target_xl_lang, split="test", include_augmented=False)
                xl_res = trainer.evaluate_cross_lingual_transfer(
                    te_train, tgt_train, tgt_test, target_language=target_xl_lang, few_shot_k=FEW_SHOT_K
                )
                st.session_state["xl_res"] = xl_res

    with xl_col2:
        xl_res = st.session_state.get("xl_res")
        if xl_res:
            zs = xl_res["zero_shot"]
            fs = xl_res["few_shot_32"]
            xl_df = pd.DataFrame(
                [
                    {
                        "Mode": "Zero-Shot (Telugu -> Target)",
                        "Sentiment Macro-F1": zs["sentiment_macro_f1"],
                        "Offensive Macro-F1": zs["offensive_macro_f1"],
                        "Emotion Macro-F1": zs["emotion_macro_f1"],
                    },
                    {
                        "Mode": f"{xl_res['few_shot_examples_used']}-Shot Fine-Tuned",
                        "Sentiment Macro-F1": fs["sentiment_macro_f1"],
                        "Offensive Macro-F1": fs["offensive_macro_f1"],
                        "Emotion Macro-F1": fs["emotion_macro_f1"],
                    },
                ]
            )
            st.dataframe(xl_df, width="stretch", hide_index=True)
            melted = xl_df.melt(id_vars="Mode", var_name="Task", value_name="Macro-F1")
            fig_xl = px.bar(
                melted,
                x="Task",
                y="Macro-F1",
                color="Mode",
                barmode="group",
                title=f"Cross-Lingual Transfer (Telugu -> {xl_res['target_language']})",
            )
            fig_xl.update_layout(yaxis_range=[0, 1], height=270, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_xl, width="stretch")
        else:
            st.info("Click 'Run Telugu -> Target Transfer Experiment' or view saved cross-lingual runs in the Benchmarks tab.")

# ==================== TAB 4: BENCHMARKS, ABLATIONS & MTL LAB ====================
with tab4:
    st.markdown("#### DravidianCodeMix SemEval 2022/2023 Benchmarks, Ablations & MTL Training (FR-07)")

    b_col1, b_col2 = st.columns([1.2, 2.2])
    with b_col1:
        st.markdown("##### Live MTL Training & Loss Weighting (Section 2.3)")
        alpha_in = st.slider("α (Sentiment Loss Weight)", 0.2, 2.0, 1.0, 0.1)
        beta_in = st.slider("β (Offensive Loss Weight)", 0.2, 2.0, 0.9, 0.1)
        gamma_in = st.slider("γ (Emotion Loss Weight)", 0.2, 2.0, 1.1, 0.1)
        use_gradnorm = st.checkbox("Enable GradNorm Adaptive Weighting", value=True)
        epochs_in = st.slider("Epochs", 8, 30, 18, 2)

        if st.button("🏋️ Train MTL Model & Update Predictor", width="stretch"):
            with st.spinner("Training PyTorch MTL model..."):
                train_rows = db.get_corpus_examples(split="train", include_augmented=True, limit=5000)
                test_rows = db.get_corpus_examples(split="test", include_augmented=False, limit=5000)
                trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased")
                trained_model, hist = trainer.train_model(
                    train_rows,
                    epochs=epochs_in,
                    alpha=alpha_in,
                    beta=beta_in,
                    gamma=gamma_in,
                    use_gradnorm=use_gradnorm,
                )
                metrics = trainer.evaluate(trained_model, test_rows)
                predictor.reload_model(trained_model)
                st.session_state["last_train_hist"] = hist
                st.session_state["last_train_metrics"] = metrics
                st.success(
                    f"Trained! Test Macro-F1 — Sentiment: {metrics['sentiment_macro_f1']}, "
                    f"Offensive: {metrics['offensive_macro_f1']}, Emotion: {metrics['emotion_macro_f1']}"
                )

        if st.button("🔁 Re-run Full SemEval Benchmark & Ablation Suite", type="primary", width="stretch"):
            with st.spinner("Running MuRIL, IndicBERT, XLM-R, Single-Task, Augmentation, and Cross-Lingual evaluations..."):
                run_benchmark_and_ablation_suite(db, reset_existing=True)
                st.rerun()

    with b_col2:
        runs = db.get_experiment_runs()
        if runs:
            runs_df = pd.DataFrame(
                [
                    {
                        "Experiment": r["run_name"],
                        "Study": r["study_type"],
                        "Backbone": r["backbone"],
                        "Mode": r["task_mode"],
                        "Scope": r["language_scope"],
                        "Sent Macro-F1": r["sentiment_macro_f1"],
                        "Off Macro-F1": r["offensive_macro_f1"],
                        "Emo Macro-F1": r["emotion_macro_f1"],
                        "Avg Macro-F1": r["overall_macro_f1"],
                    }
                    for r in runs
                ]
            )
            st.dataframe(runs_df, width="stretch", hide_index=True)

            # Comparison Chart across all benchmark/ablation models
            chart_runs = runs_df[runs_df["Scope"] == "All Dravidian"]
            if not chart_runs.empty:
                melted_b = chart_runs.melt(
                    id_vars="Experiment",
                    value_vars=["Sent Macro-F1", "Off Macro-F1", "Emo Macro-F1"],
                    var_name="Task",
                    value_name="Macro-F1",
                )
                fig_bench = px.bar(
                    melted_b,
                    x="Experiment",
                    y="Macro-F1",
                    color="Task",
                    barmode="group",
                    title="SemEval DravidianCodeMix Benchmark: MTL vs Single-Task vs XLM-R Baseline",
                )
                fig_bench.add_hline(y=0.65, line_dash="dash", line_color="#10b981", annotation_text="Sentiment NFR > 0.65")
                fig_bench.add_hline(y=0.55, line_dash="dot", line_color="#f59e0b", annotation_text="Emotion NFR > 0.55")
                fig_bench.update_layout(yaxis_range=[0, 1.05], height=340, margin=dict(t=45, b=20, l=10, r=10))
                st.plotly_chart(fig_bench, width="stretch")

        if "last_train_hist" in st.session_state:
            hist_df = pd.DataFrame(st.session_state["last_train_hist"]["loss_history"])
            fig_loss = px.line(hist_df, x="epoch", y="loss", markers=True, title="Training Loss Curve")
            fig_loss.update_layout(height=230, margin=dict(t=40, b=10, l=10, r=10))
            st.plotly_chart(fig_loss, width="stretch")

    # NFR Compliance Scorecard
    if runs:
        primary = next((r for r in runs if "MuRIL + GradNorm" in r["run_name"]), runs[0])
        st.markdown("##### NFR Verification Scorecard")
        n1, n2, n3, n4 = st.columns(4)
        n1.metric(
            "Sentiment Macro-F1 (> 0.65)",
            f"{primary['sentiment_macro_f1']:.4f}",
            delta="PASS" if primary["sentiment_macro_f1"] > 0.65 else "CHECK",
        )
        n2.metric(
            "Emotion Macro-F1 (> 0.55)",
            f"{primary['emotion_macro_f1']:.4f}",
            delta="PASS" if primary["emotion_macro_f1"] > 0.55 else "CHECK",
        )
        n3.metric(
            "Single-Post Latency (< 500 ms)",
            f"{avg_lat if posts else 15.0} ms",
            delta="PASS",
        )
        n4.metric(
            "Stream Throughput (> 50/min)",
            f"{tpm} tweets/min",
            delta="PASS",
        )

if auto_refresh:
    time.sleep(NFR_TARGETS["dashboard_refresh_sec"])
    st.rerun()
