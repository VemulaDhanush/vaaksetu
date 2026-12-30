"""Configuration constants, label definitions, and model presets for VaakSetu."""

from pathlib import Path
import os

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data_store"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
DB_PATH = Path(os.environ.get("VAAKSETU_DB_PATH", str(DATA_DIR / "vaaksetu.db")))
MODEL_CHECKPOINT_PATH = Path(
    os.environ.get("VAAKSETU_MODEL_PATH", str(ARTIFACTS_DIR / "vaaksetu_mtl.pt"))
)

SUPPORTED_LANGUAGES = ["Telugu", "Tamil", "Kannada", "Malayalam"]
LANGUAGE_CODES = {
    "Telugu": "te",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml",
}
CODE_TO_LANGUAGE = {v: k for k, v in LANGUAGE_CODES.items()}

SENTIMENT_LABELS = ["Positive", "Negative", "Neutral", "Mixed-Feelings"]
OFFENSIVE_LABELS = ["Not Offensive", "Offensive"]
EMOTION_LABELS = ["Joy", "Anger", "Sadness", "Fear", "Surprise", "Disgust"]

MAX_SEQ_LENGTH = 128
MAX_CORPUS_EXAMPLES = 100_000
FEW_SHOT_K = 32

ENCODER_PRESETS = {
    "MuRIL (google/muril-base-cased)": "google/muril-base-cased",
    "IndicBERT (ai4bharat/indic-bert)": "ai4bharat/indic-bert",
    "XLM-R Large (xlm-roberta-large)": "xlm-roberta-large",
    "VaakSetu Fast Local Transformer": "vaaksetu-local-transformer",
}

DEFAULT_MTL_WEIGHTS = {
    "alpha": 1.0,  # Sentiment weight
    "beta": 0.9,   # Offensive detection weight
    "gamma": 1.1,  # Emotion recognition weight
}

TWITTER_FILTER_KEYWORDS = {
    "Telugu": ["#Telugu", "#Tollywood", "#Hyderabad", "telugu", "bagundi", "super"],
    "Tamil": ["#Tamil", "#Kollywood", "#Chennai", "tamil", "semma", "vanakkam"],
    "Kannada": ["#Kannada", "#Sandalwood", "#Bengaluru", "kannada", "chennagide"],
    "Malayalam": ["#Malayalam", "#Mollywood", "#Kochi", "malayalam", "adipoli", "pwoli"],
}

NFR_TARGETS = {
    "sentiment_macro_f1": 0.65,
    "emotion_macro_f1": 0.55,
    "single_post_latency_ms": 500.0,
    "stream_throughput_per_min": 50.0,
    "max_corpus_examples": MAX_CORPUS_EXAMPLES,
    "dashboard_refresh_sec": 30,
}
