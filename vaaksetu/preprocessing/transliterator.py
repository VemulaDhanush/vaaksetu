"""Romanised-to-native Dravidian transliteration using Aksharamukha + phonetic rules."""

from __future__ import annotations

import ast
import re
from typing import Dict, Set

# Python 3.14/3.15 removed ast.Str; aksharamukha 2.3 imports it at module load time.
if not hasattr(ast, "Str"):
    ast.Str = ast.Constant  # type: ignore[attr-defined]

try:
    from aksharamukha import transliterate as _akshara_transliterate

    AKSHARAMUKHA_AVAILABLE = True
except Exception:  # pragma: no cover - fallback if library unavailable
    _akshara_transliterate = None
    AKSHARAMUKHA_AVAILABLE = False

from .script_detector import ScriptDetector

# Common English words preserved verbatim in code-mixed social media text
ENGLISH_PRESERVE_WORDS: Set[str] = {
    "the", "is", "am", "are", "was", "were", "be", "been", "this", "that",
    "these", "those", "very", "good", "bad", "nice", "best", "worst", "movie",
    "film", "song", "trailer", "acting", "story", "music", "hero", "heroine",
    "director", "review", "rating", "super", "awesome", "amazing", "horrible",
    "terrible", "boring", "waste", "trash", "stupid", "idiot", "love", "hate",
    "happy", "sad", "angry", "fear", "scary", "shocked", "wow", "omg", "lol",
    "bro", "sir", "madam", "guys", "friends", "today", "night", "morning",
    "not", "no", "yes", "but", "and", "or", "for", "with", "from", "you",
    "we", "they", "he", "she", "it", "my", "your", "our", "in", "on", "at",
    "to", "of", "a", "an", "so", "too", "really", "totally", "completely",
    "just", "only", "feeling", "mixed", "ok", "okay", "fine", "great", "poor",
    "average", "decent", "emotional", "goosebumps", "climax", "first", "half",
    "second", "blockbuster", "flop", "disaster", "hit", "mass", "class",
    "traffic", "rain", "weather", "food", "service", "app", "update", "news",
    "video", "post", "comment", "tweet", "share", "like", "subscribe", "fake",
    "scam", "fraud", "danger", "alert", "safe", "peace", "justice", "please",
    "sorry", "thank", "thanks", "welcome", "hello", "hi", "bye", "congrats",
}

# High-precision colloquial Roman-to-Native lexicon for Dravidian social media terms
COLLOQUIAL_NATIVE_LEXICON: Dict[str, Dict[str, str]] = {
    "Telugu": {
        "namaskaram": "నమస్కారం",
        "bagundi": "బాగుంది",
        "baagundi": "బాగుంది",
        "chala": "చాలా",
        "chaala": "చాలా",
        "superga": "సూపర్‌గా",
        "keka": "కేక",
        "thopu": "తోపు",
        "chetta": "చెత్త",
        "chetha": "చెత్త",
        "darunam": "దారుణం",
        "bhayam": "భయం",
        "kopam": "కోపం",
        "badha": "బాధ",
        "santhosham": "సంతోషం",
        "anandam": "ఆనందం",
        "ashcharyam": "ఆశ్చర్యం",
        "asahyam": "అసహ్యం",
        "ledu": "లేదు",
        "undi": "ఉంది",
        "enduku": "ఎందుకు",
        "emito": "ఏమిటో",
        "abbo": "అబ్బో",
        "mast": "మస్త్",
        "nuvvu": "నువ్వు",
        "nenu": "నేను",
        "mana": "మన",
        "telugu": "తెలుగు",
        "parledu": "పర్లేదు",
        "konchem": "కొంచెం",
        "assalu": "అస్సలు",
        "bale": "భలే",
        "pichi": "పిచ్చి",
        "vedhava": "వెధవ",
        "donga": "దొంగ",
        "mosam": "మోసం",
    },
    "Tamil": {
        "vanakkam": "வணக்கம்",
        "romba": "ரொம்ப",
        "nalla": "நல்ல",
        "semma": "செம்ம",
        "mokka": "மொக்கை",
        "mosam": "மோசம்",
        "irukku": "இருக்கு",
        "illa": "இல்ல",
        "konjam": "கொஞ்சம்",
        "nandri": "நன்றி",
        "santhosham": "சந்தோஷம்",
        "kovam": "கோவம்",
        "sogam": "சோகம்",
        "bayam": "பயம்",
        "athirchi": "அதிர்ச்சி",
        "aruvappu": "அருவருப்பு",
        "tamil": "தமிழ்",
        "vera": "வேற",
        "machan": "மச்சான்",
        "thala": "தல",
        "enna": "என்ன",
        "ennada": "என்னடா",
        "aama": "ஆமா",
        "supera": "சூப்பரா",
        "kevalam": "கேவலம்",
        "muttal": "முட்டாள்",
        "kalakkal": "கலக்கல்",
        "paravala": "பரவால",
    },
    "Kannada": {
        "namaskara": "ನಮಸ್ಕಾರ",
        "chennagide": "ಚೆನ್ನಾಗಿದೆ",
        "channagide": "ಚೆನ್ನಾಗಿದೆ",
        "tumba": "ತುಂಬಾ",
        "thumba": "ತುಂಬಾ",
        "olledu": "ಒಳ್ಳೆದು",
        "ketta": "ಕೆಟ್ಟ",
        "sakkath": "ಸಕ್ಕತ್",
        "kannada": "ಕನ್ನಡ",
        "khushi": "ಖುಷಿ",
        "kopa": "ಕೋಪ",
        "dukha": "ದುಃಖ",
        "bhaya": "ಭಯ",
        "ashcharya": "ಆಶ್ಚರ್ಯ",
        "asahya": "ಅಸಹ್ಯ",
        "illa": "ಇಲ್ಲ",
        "ide": "ಇದೆ",
        "beku": "ಬೇಕು",
        "beda": "ಬೇಡ",
        "maga": "ಮಗ",
        "guru": "ಗುರು",
        "ayyo": "ಅಯ್ಯೋ",
        "mosagara": "ಮೋಸಗಾರ",
        "daridra": "ದರಿದ್ರ",
        "parvagilla": "ಪರ್ವಾಗಿಲ್ಲ",
    },
    "Malayalam": {
        "namaskaram": "നമസ്കാരം",
        "adipoli": "അടിപൊളി",
        "pwoli": "പൊളി",
        "poli": "പൊളി",
        "kollam": "കൊള്ളാം",
        "nannayi": "നന്നായി",
        "mosham": "മോശം",
        "ishtam": "ഇഷ്ടം",
        "malayalam": "മലയാളം",
        "santhosham": "സന്തോഷം",
        "deshyam": "ദേഷ്യം",
        "sankadam": "സങ്കടം",
        "pedi": "പേടി",
        "athbhutham": "അത്ഭുതം",
        "arappu": "അറപ്പ്",
        "illa": "ഇല്ല",
        "undu": "ഉണ്ട്",
        "entha": "എന്താ",
        "enthu": "എന്ത്",
        "machane": "മച്ചാനെ",
        "sheriyanu": "ശരിയാണ്",
        "kuzhappamilla": "കുഴപ്പമില്ല",
        "verum": "വെറും",
        "patti": "പട്ടി",
        "mandan": "മണ്ടൻ",
        "bhayankaram": "ഭയങ്കരം",
    },
}


class DravidianTransliterator:
    """Transliterates Romanised Dravidian tokens into native scripts via Aksharamukha."""

    def __init__(self) -> None:
        self._detector = ScriptDetector()

    @staticmethod
    def _normalize_colloquial_roman(token: str) -> str:
        """Normalize repeated social-media vowels/consonants before transliteration."""
        cleaned = re.sub(r"([a-zA-Z])\1{2,}", r"\1\1", token)
        cleaned = cleaned.replace("aa", "A").replace("ee", "I").replace("oo", "U")
        return cleaned

    def transliterate_token(self, token: str, target_language: str) -> str:
        """Transliterate a single Roman token if it appears Dravidian rather than English."""
        if not token or token.startswith(("#", "@", "http")):
            return token

        match = re.match(r"^([^a-zA-Z]*)([a-zA-Z]+)([^a-zA-Z]*)$", token)
        if not match:
            return token

        prefix, core, suffix = match.groups()
        lower_core = core.lower()

        if lower_core in ENGLISH_PRESERVE_WORDS or len(lower_core) <= 1:
            return token

        lexicon = COLLOQUIAL_NATIVE_LEXICON.get(target_language, {})
        if lower_core in lexicon:
            return f"{prefix}{lexicon[lower_core]}{suffix}"

        # Heuristic: transliterate Roman tokens via Aksharamukha ITRANS -> target script
        if AKSHARAMUKHA_AVAILABLE and _akshara_transliterate is not None:
            try:
                norm = self._normalize_colloquial_roman(lower_core)
                converted = _akshara_transliterate.process("ITRANS", target_language, norm)
                if converted and converted != norm:
                    return f"{prefix}{converted}{suffix}"
            except Exception:
                pass
        return token

    def transliterate(self, text: str, target_language: str | None = None) -> Dict[str, object]:
        """Detect scripts and transliterate Romanised Dravidian segments to native script."""
        analysis = self._detector.analyze(text)
        lang = target_language or analysis.detected_language_hint
        if lang not in {"Telugu", "Tamil", "Kannada", "Malayalam"}:
            lang = "Telugu"

        words = re.findall(r"\S+", text)
        converted_tokens = []
        transliterated_count = 0

        for word in words:
            if any(self._detector.classify_char(ch) == "Roman" for ch in word):
                out_word = self.transliterate_token(word, lang)
                if out_word != word:
                    transliterated_count += 1
                converted_tokens.append(out_word)
            else:
                converted_tokens.append(word)

        return {
            "original_text": text,
            "transliterated_text": " ".join(converted_tokens),
            "target_language": lang,
            "primary_script": analysis.primary_script,
            "is_code_mixed": analysis.is_code_mixed,
            "script_counts": analysis.script_counts,
            "script_ratios": analysis.script_ratios,
            "transliterated_token_count": transliterated_count,
        }


def transliterate_text(text: str, target_language: str | None = None) -> Dict[str, object]:
    """Convenience function to transliterate code-mixed Dravidian text."""
    return DravidianTransliterator().transliterate(text, target_language=target_language)
