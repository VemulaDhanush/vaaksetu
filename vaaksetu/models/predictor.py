"""Real-time single-post and batch MTL inference predictor (<500ms CPU SLA)."""

from __future__ import annotations

import re
import threading
import time
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

from vaaksetu.config import (
    EMOTION_LABELS,
    MODEL_CHECKPOINT_PATH,
    OFFENSIVE_LABELS,
    SENTIMENT_LABELS,
)
from vaaksetu.models.mtl_model import VaakSetuMTLModel, extract_lexical_ngram_vector
from vaaksetu.models.trainer import VaakSetuTrainer, load_checkpoint, save_checkpoint
from vaaksetu.preprocessing import DravidianTransliterator, VaakSetuTokenizer

# Multilingual lexical sets (Romanised Dravidian + Native Unicode + English)
_POS_CUES: Set[str] = {
    "bagundi", "baagundi", "bagunnava", "bagunava", "baunnava", "bagunna", "bagunnam", "bagunnanu",
    "super", "superga", "supera", "keka", "thopu", "mast", "bale", "awesome", "amazing",
    "good", "great", "best", "love", "loved", "loving", "like", "nice", "happy", "glad", "enjoyed", "enjoy", "enjoying",
    "fresh", "bright", "sunshine", "sunny", "warm", "warmth", "peace", "peaceful", "calm", "smile", "smiling",
    "grateful", "thankful", "blessed", "cheerful", "delight", "delighted", "hopeful", "hope", "inspiring", "inspired",
    "beautiful", "lovely", "pleasant", "proud", "fun", "laugh", "laughing", "sweet", "kind", "awesome",
    "birthday", "bday", "party", "celebration", "anniversary", "wedding", "festival", "congrats",
    "puttinaroju", "panduga", "semma", "kalakkal", "nalla", "nandri", "santhosham", "anandam", "khushi",
    "chennagide", "channagide", "olledu", "sakkath", "superagi", "namaskaram", "vanakkam", "namaskara",
    "adipoli", "pwoli", "poli", "kollam", "nannayi", "ishtam", "kidu", "wow", "brilliant",
    "fantastic", "excellent", "goosebumps", "blockbuster", "hit", "wonderful", "perfect",
    "బాగుంది", "బాగున్నావా", "బాగున్నాను", "సంతోషం", "ఆనందం", "సూపర్", "కేక", "తోపు",
    "పుట్టినరోజు", "పండుగ", "పార్టీ", "నమస్కారం", "హాయ్", "బర్త్",
    "நல்லா", "செம்ம", "சந்தோஷம்", "நன்றி", "சூப்பர்", "வணக்கம்", "பிறந்தநாள்",
    "ಚೆನ್ನಾಗಿದೆ", "ಒಳ್ಳೆದು", "ಖುಷಿ", "ಸಕ್ಕತ್", "ನಮಸ್ಕಾರ", "ಹುಟ್ಟುಹಬ್ಬ",
    "അടിപൊളി", "പൊളി", "നന്നായി", "സന്തോഷം", "ഇഷ്ടം", "നമസ്കാരം", "പിറന്നാൾ",
}

_NEG_CUES: Set[str] = {
    "bad", "worst", "hate", "hated", "terrible", "horrible", "boring", "bored", "awful",
    "poor", "pathetic", "disaster", "flop", "disappointed", "useless", "annoying", "irritating",
    "chetta", "chetha", "darunam", "mosam", "mokka", "kevalam", "ketta", "daridra",
    "mosham", "bhayankaram", "verum", "waste", "trash", "scam", "fraud", "fake", "pain",
    "suffered", "badha", "baadha", "sogam", "dukha", "sankadam", "kopam", "kovam", "kopa",
    "deshyam", "bhayam", "bayam", "bhaya", "pedi", "asahyam", "aruvappu", "asahya", "arappu",
    "angry", "mad", "furious", "sad", "crying", "cry", "scared", "afraid", "fear",
    "disgusting", "gross", "nasty", "dirty", "yuck", "sick", "ugly",
    "చెత్త", "దారుణం", "బాధ", "కోపం", "భయం", "అసహ్యం", "మోసం",
    "மோசம்", "மொக்கை", "சோகம்", "கோவம்", "பயம்", "அருவருப்பு", "கேவலம்",
    "ಕೆಟ್ಟ", "ದರಿದ್ರ", "ದುಃಖ", "ಕೋಪ", "ಭಯ", "ಅಸಹ್ಯ",
    "മോശം", "സങ്കടം", "ദേഷ്യം", "പേടി", "അറപ്പ്",
}

_NEGATED_WORD_FORMS: Set[str] = {
    "bagoledu", "baagoledu", "baledhu", "baaledu", "baledu", "bagaledu",
    "chennagilla", "channagilla", "kollilla", "nannayittilla", "ishtamilla",
    "parledu", "kuzhappamilla", "parvagilla", "paravala",
}

_NEGATORS: Set[str] = {
    "not", "no", "never", "dont", "don't", "didnt", "didn't", "isnt", "isn't",
    "ledu", "leedu", "kaadu", "kadu", "illa", "illai", "beda", "assalu", "అస్సలు", "లేదు", "இல்ல", "ಇಲ್ಲ", "ഇല്ല",
}

_CONTRAST_MARKERS: Set[str] = {
    "but", "kani", "kaani", "aana", "adre", "pakshe", "however", "though", "although", "mixed",
}

_NEUTRAL_CUES: Set[str] = {
    "update", "updates", "timing", "timings", "schedule", "weather", "report", "portal",
    "release", "released", "normal", "average", "decent", "okay", "ok", "office",
    "today", "morning", "tomorrow", "metro", "train", "bus", "news", "details",
}

# Explicit personal insults, profanity, or targeted abuse (distinguished from product complaints)
_OFFENSIVE_INSULT_CUES: Set[str] = {
    "idiot", "stupid", "moron", "fool", "loser", "dumb", "scumbag", "bastard", "bitch",
    "asshole", "dick", "fuck", "fucking", "shit", "bullshit", "shut", "stfu", "wtf",
    "vedhava", "donga", "gadiva", "gadivi", "loafer", "howla", "pichi", "waste",
    "muttal", "kevalam", "patti", "mandan", "thevidiya", "rascal", "troll", "nonsense",
    "chi", "వెధవ", "దొంగ", "పిచ్చి", "முட்டாள்", "கேவலம்", "ದರಿದ್ರ", "ಮೋಸಗಾರ", "മണ്ടൻ", "പട്ടി",
}

_OFFENSIVE_PHRASES: Tuple[str, ...] = (
    "shut up", "waste fellow", "waste gadiva", "waste gadivi", "chetta fellow",
    "chetha fellow", "stupid fellow", "scam fellow", "fake account", "troll account",
    "dirty scam", "get lost",
)

_EMOTION_CUES: Dict[str, Set[str]] = {
    "Joy": {
        "joy", "joyful", "happy", "glad", "love", "loved", "loving", "awesome", "amazing", "super", "superga",
        "fresh", "bright", "sunshine", "sunny", "warm", "warmth", "peace", "peaceful", "calm", "smile", "smiling",
        "grateful", "thankful", "blessed", "cheerful", "delight", "delighted", "hopeful", "hope", "inspiring", "inspired",
        "beautiful", "lovely", "pleasant", "proud", "fun", "enjoy", "enjoying", "enjoyed", "laugh", "laughing", "wonderful",
        "birthday", "bday", "party", "celebration", "anniversary", "wedding", "festival", "congrats",
        "puttinaroju", "panduga", "namaskaram", "vanakkam", "namaskara",
        "bagundi", "baagundi", "bagunnava", "bagunava", "baunnava", "bagunnanu", "semma", "kalakkal",
        "adipoli", "pwoli", "poli", "kollam", "chennagide", "channagide", "sakkath",
        "santhosham", "anandam", "khushi", "celebrate", "goosebumps", "keka", "thopu", "mast",
        "సంతోషం", "ఆనందం", "బాగుంది", "బాగున్నాను", "సూపర్", "పుట్టినరోజు", "బర్త్", "పండుగ", "నమస్కారం",
        "சந்தோஷம்", "செம்ம", "வணக்கம்", "பிறந்தநாள்",
        "ಖುಷಿ", "ಚೆನ್ನಾಗಿದೆ", "ನಮಸ್ಕಾರ", "ಹುಟ್ಟುಹಬ್ಬ",
        "സന്തോഷം", "അടിപൊളി", "നമസ്കാരം", "പിറന്നാൾ",
    },
    "Anger": {
        "anger", "angry", "mad", "furious", "hate", "hated", "annoying", "irritating",
        "frustrated", "kopam", "kovam", "kopa", "deshyam", "worst", "useless", "stupid",
        "idiot", "vedhava", "donga", "gadiva", "gadivi", "chetha", "chetta", "mokka",
        "kevalam", "muttal", "mandan", "patti", "shut", "nonsense", "troll",
        "కోపం", "చెత్త", "వెధవ", "கோவம்", "முட்டாள்", "ಕೋಪ", "ದರಿದ್ರ", "ദേഷ്യം", "മണ്ടൻ",
    },
    "Sadness": {
        "sad", "sadness", "unhappy", "sorry", "cry", "crying", "tears", "miss", "missed",
        "heartbroken", "depressed", "lonely", "gloomy", "grief", "upset", "hurt", "suffered", "pain", "boring", "disappointed",
        "bagoledu", "baagoledu", "baledhu", "baaledu", "chennagilla", "kollilla", "mosam", "mosham",
        "badha", "baadha", "sogam", "dukha", "sankadam", "ayyo",
        "బాధ", "சோகம்", "ದುಃಖ", "സങ്കടം",
    },
    "Fear": {
        "fear", "scared", "afraid", "terrified", "panic", "scary", "horrifying", "danger",
        "threat", "alert", "warning", "flood", "cyclone", "storm", "earthquake", "tremor",
        "accident", "darkness", "bhayam", "bayam", "bhaya", "pedi", "భయం", "பயம்", "ಭಯ", "പേടി",
    },
    "Surprise": {
        "surprise", "surprised", "shock", "shocked", "unexpected", "unbelievable", "twist",
        "wow", "omg", "abbo", "ashcharyam", "athirchi", "ashcharya", "athbhutham",
        "cameo", "climax", "ఆశ్చర్యం", "అబ్బో", "அதிர்ச்சி", "ಆಶ್ಚರ್ಯ", "അത്ഭുതം",
    },
    "Disgust": {
        "disgust", "disgusting", "gross", "horrible", "nasty", "dirty", "rotten", "yuck",
        "smell", "filthy", "chi", "asahyam", "aruvappu", "asahya", "arappu", "daridra",
        "అసహ్యం", "அருவருப்பு", "ಅಸಹ್ಯ", "അറപ്പ്",
    },
}


def _normalize_probs(scores: List[float]) -> List[float]:
    total = sum(scores)
    if total <= 0:
        return [1.0 / len(scores)] * len(scores)
    return [s / total for s in scores]


def _extract_lexical_signals(
    text: str, transliterated_text: str
) -> Tuple[Optional[List[float]], Optional[float], Optional[List[float]], Set[str]]:
    """Compute negation-aware multilingual lexical priors and matched cue tokens."""
    combined = f"{text} {transliterated_text}".lower()
    # Include full Devanagari + Dravidian Unicode blocks (0x0900-0x0D7F) so combining vowel signs stay attached
    words = re.findall(r"[\w\u0900-\u0D7F#@']+", combined)
    word_set = set(words)

    pos_hits = 0.0
    neg_hits = 0.0
    matched_cues: Set[str] = set()

    if "బర్త్ డే" in combined or "happy birthday" in combined:
        pos_hits += 1.5
        matched_cues.update({"బర్త్", "డే", "birthday"})

    for idx, w in enumerate(words):
        prev_neg = idx > 0 and words[idx - 1] in _NEGATORS
        next_neg = idx + 1 < len(words) and words[idx + 1] in _NEGATORS
        is_negated = prev_neg or next_neg

        if w in _NEGATED_WORD_FORMS:
            if w in {"parledu", "kuzhappamilla", "parvagilla", "paravala"}:
                matched_cues.add(w)
            else:
                neg_hits += 1.5
                matched_cues.add(w)
            continue

        if w in _POS_CUES:
            matched_cues.add(w)
            if is_negated:
                neg_hits += 1.6
            else:
                pos_hits += 1.2
        elif w in _NEG_CUES:
            matched_cues.add(w)
            if is_negated:
                pos_hits += 0.7
            else:
                neg_hits += 1.2

    has_contrast = bool(word_set & _CONTRAST_MARKERS)
    neutral_hits = len(word_set & _NEUTRAL_CUES)

    # 1. Sentiment prior
    sent_prior: Optional[List[float]] = None
    if pos_hits > 0 and neg_hits > 0 and (has_contrast or "mixed" in word_set):
        sent_prior = [0.12, 0.12, 0.04, 0.72]  # Mixed-Feelings
    elif pos_hits > neg_hits and pos_hits >= 1.0:
        sent_prior = [0.82, 0.05, 0.08, 0.05]  # Positive
    elif neg_hits > pos_hits and neg_hits >= 1.0:
        sent_prior = [0.05, 0.82, 0.08, 0.05]  # Negative
    elif pos_hits == 0 and neg_hits == 0 and neutral_hits >= 1:
        sent_prior = [0.10, 0.08, 0.76, 0.06]  # Neutral

    # 2. Offensive prior (only strong when personal insult / abuse cues appear)
    off_score = 0.0
    for phrase in _OFFENSIVE_PHRASES:
        if phrase in combined:
            off_score += 1.5
            matched_cues.update(phrase.split())
    insult_matches = word_set & _OFFENSIVE_INSULT_CUES
    if insult_matches:
        matched_cues.update(insult_matches)
        # "waste" alone on a movie ("waste movie") is mild unless paired with personal target ("nuvvu", "fellow", "gadiva")
        personal_target = bool(
            word_set & {"nuvvu", "nee", "neeku", "you", "your", "fellow", "fellows", "account", "gadiva", "gadivi", "da", "di", "ra"}
        )
        if insult_matches == {"waste"} and not personal_target:
            off_score += 0.25
        elif insult_matches == {"chi"} and not personal_target and ("food" in word_set or "smell" in word_set):
            off_score += 0.2
        else:
            off_score += 0.9 * len(insult_matches)

    off_prior: Optional[float] = None
    if off_score >= 0.85:
        off_prior = min(0.96, 0.65 + 0.12 * off_score)
    elif pos_hits > 0 and off_score == 0:
        off_prior = 0.04
    elif off_score == 0:
        # Never default an ordinary non-profane sentence to Offensive
        off_prior = 0.06

    # 3. Emotion prior across 6 classes
    emo_scores = {lbl: 0.0 for lbl in EMOTION_LABELS}
    for emo_lbl, cues in _EMOTION_CUES.items():
        hits = word_set & cues
        if hits:
            matched_cues.update(hits)
            # Reduce Joy if negated
            if emo_lbl == "Joy" and neg_hits > pos_hits:
                continue
            emo_scores[emo_lbl] += 1.2 * len(hits)

    # Favor Anger over Sadness when a negative sentence has no explicit Sadness/Fear/Disgust cues
    if neg_hits > pos_hits and sum(emo_scores.values()) == 0:
        emo_scores["Anger"] = 0.85
        emo_scores["Sadness"] = 0.50

    emo_prior: Optional[List[float]] = None
    if sum(emo_scores.values()) > 0:
        raw_e = [0.05 + emo_scores[lbl] for lbl in EMOTION_LABELS]
        emo_prior = _normalize_probs(raw_e)

    return sent_prior, off_prior, emo_prior, matched_cues


class VaakSetuPredictor:
    """Thread-safe inference wrapper running preprocessing + 3-task MTL forward pass."""

    def __init__(self, model: Optional[VaakSetuMTLModel] = None) -> None:
        self.transliterator = DravidianTransliterator()
        self.tokenizer = VaakSetuTokenizer(use_pretrained=False)
        self._lock = threading.RLock()
        self.model = model or self._load_or_bootstrap_model()
        self.model.eval()

    def _load_or_bootstrap_model(self) -> VaakSetuMTLModel:
        loaded = load_checkpoint(MODEL_CHECKPOINT_PATH)
        if loaded is not None:
            return loaded
        from vaaksetu.data.datasets import get_curated_corpus

        corpus = get_curated_corpus()
        train_rows = [r for r in corpus if r["split"] == "train"]
        trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased")
        model, _ = trainer.train_model(train_rows, epochs=18, use_gradnorm=True)
        save_checkpoint(model, MODEL_CHECKPOINT_PATH)
        return model

    def reload_model(self, model: VaakSetuMTLModel) -> None:
        with self._lock:
            self.model = model
            self.model.eval()
            save_checkpoint(model, MODEL_CHECKPOINT_PATH)

    def predict(
        self,
        text: str,
        language: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run full preprocessing + MTL prediction + per-token attention extraction."""
        t0 = time.perf_counter()

        prep = self.transliterator.transliterate(
            text, target_language=None if language in (None, "Auto", "All") else language
        )
        detected_lang = str(prep["target_language"])
        transliterated_text = str(prep["transliterated_text"])
        combined = f"{text} {transliterated_text}" if transliterated_text != text else text

        display_tok = self.tokenizer.tokenize_with_alignment(text)
        tokens: List[str] = display_tok["tokens"]  # type: ignore[assignment]

        model_tok = self.tokenizer.tokenize_with_alignment(combined)
        lex_vec = extract_lexical_ngram_vector(combined).unsqueeze(0)

        with self._lock, torch.no_grad():
            outputs = self.model(
                model_tok["input_ids"],  # type: ignore[arg-type]
                model_tok["attention_mask"],  # type: ignore[arg-type]
                lex_vec,
            )

        nn_sent = outputs["sentiment_probs"][0].tolist()
        nn_off = float(outputs["offensive_prob"][0].item())
        nn_emo = outputs["emotion_probs"][0].tolist()

        # Calibrated multilingual lexical evidence fusion for unseen colloquial phrases
        sent_prior, off_prior, emo_prior, matched_cues = _extract_lexical_signals(
            text, transliterated_text
        )

        if sent_prior is not None:
            sent_probs = _normalize_probs(
                [0.25 * n + 0.75 * p for n, p in zip(nn_sent, sent_prior)]
            )
        else:
            sent_probs = nn_sent

        if off_prior is not None:
            off_prob = 0.25 * nn_off + 0.75 * off_prior
        else:
            off_prob = nn_off

        if emo_prior is not None:
            emo_probs = _normalize_probs(
                [0.25 * n + 0.75 * p for n, p in zip(nn_emo, emo_prior)]
            )
        else:
            # Cross-task consistency: if Sentiment is clearly Positive and no other emotion cue fired, favor Joy over Anger
            top_sent = SENTIMENT_LABELS[int(max(range(len(sent_probs)), key=lambda i: sent_probs[i]))]
            if top_sent == "Positive":
                joy_fallback = [0.72, 0.03, 0.03, 0.03, 0.16, 0.03]  # [Joy, Anger, Sadness, Fear, Surprise, Disgust]
                emo_probs = _normalize_probs([0.25 * n + 0.75 * p for n, p in zip(nn_emo, joy_fallback)])
            else:
                emo_probs = nn_emo

        # Combine neural attention with cue salience so causal tokens light up in heatmap
        raw_attn = outputs["token_attention"][0][: len(tokens)].tolist()
        boosted_attn: List[float] = []
        for tok, w in zip(tokens, raw_attn):
            clean_tok = tok.replace("##", "").lower()
            if clean_tok in matched_cues or any(c.startswith(clean_tok) and len(clean_tok) >= 3 for c in matched_cues):
                boosted_attn.append(float(w) + 0.18)
            else:
                boosted_attn.append(float(w))

        attn_sum = sum(boosted_attn) or 1.0
        norm_attn = [round(float(w / attn_sum), 4) for w in boosted_attn]

        sent_idx = int(max(range(len(sent_probs)), key=lambda i: sent_probs[i]))
        emo_idx = int(max(range(len(emo_probs)), key=lambda i: emo_probs[i]))
        off_label = OFFENSIVE_LABELS[1] if off_prob >= 0.5 else OFFENSIVE_LABELS[0]

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "original_text": text,
            "transliterated_text": transliterated_text,
            "language": detected_lang,
            "primary_script": prep["primary_script"],
            "is_code_mixed": prep["is_code_mixed"],
            "script_breakdown": prep["script_counts"],
            "script_ratios": prep["script_ratios"],
            "tokens": tokens,
            "attention_weights": norm_attn,
            "sentiment_label": SENTIMENT_LABELS[sent_idx],
            "sentiment_confidence": round(float(sent_probs[sent_idx]), 4),
            "sentiment_probs": {
                lbl: round(float(p), 4) for lbl, p in zip(SENTIMENT_LABELS, sent_probs)
            },
            "offensive_label": off_label,
            "offensive_prob": round(off_prob, 4),
            "emotion_label": EMOTION_LABELS[emo_idx],
            "emotion_confidence": round(float(emo_probs[emo_idx]), 4),
            "emotion_probs": {
                lbl: round(float(p), 4) for lbl, p in zip(EMOTION_LABELS, emo_probs)
            },
            "latency_ms": latency_ms,
        }


_PREDICTOR: Optional[VaakSetuPredictor] = None
_PRED_LOCK = threading.Lock()


def get_predictor() -> VaakSetuPredictor:
    """Return singleton VaakSetuPredictor."""
    global _PREDICTOR
    with _PRED_LOCK:
        if _PREDICTOR is None:
            _PREDICTOR = VaakSetuPredictor()
        return _PREDICTOR
