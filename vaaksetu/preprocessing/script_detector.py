"""Unicode block script detector for Dravidian code-mixed social media text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List


UNICODE_RANGES = {
    "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF),
    "Tamil": (0x0B80, 0x0BFF),
    "Malayalam": (0x0D00, 0x0D7F),
    "Devanagari": (0x0900, 0x097F),
}

LANGUAGE_MARKERS = {
    "Telugu": {
        "bagundi", "baagundi", "chala", "chaala", "emiti", "ento", "ledu", "undi",
        "superga", "keka", "thopu", "chetta", "waste", "nuvvu", "nenu", "mana",
        "tollywood", "hyderabad", "telugu", "babu", "anna", "akka", "assalu",
        "cheppu", "mari", "ippudu", "enduku", "kadu", "kaadu", "mast", "abbo",
    },
    "Tamil": {
        "vanakkam", "romba", "nalla", "semma", "vera", "level", "mokka", "konjam",
        "ennada", "enna", "machan", "da", "di", "thala", "thalapathy", "chennai",
        "kollywood", "tamil", "panna", "irukku", "illa", "aama", "supera", "kadavule",
        "bayam", "kovam", "sogam", "nandri",
    },
    "Kannada": {
        "namaskara", "chennagide", "tumba", "thumba", "channagide", "hegiddira",
        "bengaluru", "sandalwood", "kannada", "maga", "guru", "olledu", "ketta",
        "illa", "ide", "hu", "beku", "beda", "yake", "eno", "sakkath", "superagi",
        "ayyo", "kopa", "bhaya", "khushi",
    },
    "Malayalam": {
        "adipoli", "pwoli", "poli", "kollam", "machane", "aliyan", "malayalam",
        "mollywood", "kochi", "kerala", "entha", "enthu", "sheriyanu", "nannayi",
        "mosham", "bhayankaram", "ishtam", "illa", "undu", "mone", "cheta",
        "santhosham", "deshyam", "sankadam", "pedi",
    },
}


@dataclass
class ScriptAnalysis:
    """Structured output of Unicode script analysis."""

    primary_script: str
    is_code_mixed: bool
    script_counts: Dict[str, int]
    script_ratios: Dict[str, float]
    token_scripts: List[Dict[str, str]]
    detected_language_hint: str


class ScriptDetector:
    """Identifies Roman, Devanagari, Telugu, Kannada, Tamil, and Malayalam scripts."""

    @staticmethod
    def classify_char(ch: str) -> str:
        cp = ord(ch)
        if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A) or (0x00C0 <= cp <= 0x024F):
            return "Roman"
        for script_name, (start, end) in UNICODE_RANGES.items():
            if start <= cp <= end:
                return script_name
        return "Other"

    def analyze(self, text: str, default_language: str = "Telugu") -> ScriptAnalysis:
        counts: Dict[str, int] = {
            "Roman": 0,
            "Devanagari": 0,
            "Telugu": 0,
            "Kannada": 0,
            "Tamil": 0,
            "Malayalam": 0,
            "Other": 0,
        }
        for ch in text:
            if ch.isspace():
                continue
            counts[self.classify_char(ch)] += 1

        alpha_total = sum(v for k, v in counts.items() if k != "Other")
        denom = alpha_total if alpha_total > 0 else max(1, sum(counts.values()))
        ratios = {k: round(v / denom, 4) for k, v in counts.items()}

        non_other = {k: v for k, v in counts.items() if k != "Other" and v > 0}
        if non_other:
            primary_script = max(non_other, key=non_other.get)
        else:
            primary_script = "Roman"

        active_scripts = [k for k, v in non_other.items() if v > 0]
        token_scripts: List[Dict[str, str]] = []
        tokens = re.findall(r"\S+", text)
        for tok in tokens:
            tok_counts: Dict[str, int] = {}
            for ch in tok:
                sc = self.classify_char(ch)
                if sc != "Other":
                    tok_counts[sc] = tok_counts.get(sc, 0) + 1
            tok_script = max(tok_counts, key=tok_counts.get) if tok_counts else "Other"
            token_scripts.append({"token": tok, "script": tok_script})

        is_code_mixed = len(active_scripts) > 1 or (
            "Roman" in active_scripts and self._has_dravidian_roman_mix(tokens)
        )
        lang_hint = detect_language_hint(text, counts, default_language=default_language)
        return ScriptAnalysis(
            primary_script=primary_script,
            is_code_mixed=is_code_mixed,
            script_counts=counts,
            script_ratios=ratios,
            token_scripts=token_scripts,
            detected_language_hint=lang_hint,
        )

    @staticmethod
    def _has_dravidian_roman_mix(tokens: List[str]) -> bool:
        lowered = {re.sub(r"[^a-z]", "", t.lower()) for t in tokens}
        for markers in LANGUAGE_MARKERS.values():
            if lowered & markers:
                return True
        return False


def detect_language_hint(
    text: str,
    script_counts: Dict[str, int] | None = None,
    default_language: str = "Telugu",
) -> str:
    """Infer Dravidian language from native script counts or Romanised vocabulary."""
    if script_counts:
        for lang in ("Telugu", "Tamil", "Kannada", "Malayalam"):
            if script_counts.get(lang, 0) > 0:
                return lang

    lowered_tokens = re.findall(r"[a-zA-Z]+", text.lower())
    scores = {lang: 0 for lang in LANGUAGE_MARKERS}
    for tok in lowered_tokens:
        for lang, markers in LANGUAGE_MARKERS.items():
            if tok in markers:
                scores[lang] += 2
        if tok.endswith(("undi", "nadu", "ga", "kandi", "rayya")):
            scores["Telugu"] += 1
        elif tok.endswith(("irukku", "panna", "ngala", "thaan")):
            scores["Tamil"] += 1
        elif tok.endswith(("gide", "iddira", "beku", "beda")):
            scores["Kannada"] += 1
        elif tok.endswith(("anu", "undu", "ayyi", "kollam")):
            scores["Malayalam"] += 1

    best_lang = max(scores, key=scores.get)
    return best_lang if scores[best_lang] > 0 else default_language


def detect_scripts(text: str, default_language: str = "Telugu") -> ScriptAnalysis:
    """Convenience helper for ScriptDetector.analyze."""
    return ScriptDetector().analyze(text, default_language=default_language)
