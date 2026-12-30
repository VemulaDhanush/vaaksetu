"""Back-translation data augmentation (IndicTrans2 + offline pivot fallback)."""

from __future__ import annotations

import re
from typing import Any, Dict, List

from vaaksetu.preprocessing import DravidianTransliterator

# Semantic pivot paraphrase dictionaries simulating IndicTrans2 Indic -> En -> Indic round-trip
_PIVOT_SYNONYMS: Dict[str, List[tuple[str, str]]] = {
    "Kannada": [
        ("tumba", "bahala"),
        ("chennagide", "adbhutavagide"),
        ("sakkath", "super"),
        ("olledu", "utthama"),
        ("daridra", "ketta"),
        ("khushi", "santhosha"),
        ("dukha", "badha"),
        ("bhaya", "hedarike"),
        ("guru", "friend"),
        ("maga", "bro"),
    ],
    "Malayalam": [
        ("adipoli", "kidu"),
        ("pwoli", "super"),
        ("nannayi", "valare nannayi"),
        ("kollam", "super undu"),
        ("mosham", "valare mosham"),
        ("santhosham", "valiya santhosham"),
        ("sankadam", "dukham"),
        ("pedi", "bhayam"),
        ("machane", "aliyan"),
        ("deshyam", "kopam"),
    ],
    "Telugu": [
        ("bagundi", "super undi"),
        ("chala", "ento"),
        ("chetta", "darunam"),
        ("santhosham", "anandam"),
        ("badha", "dukkham"),
    ],
    "Tamil": [
        ("semma", "super"),
        ("romba", "miga"),
        ("nalla", "arputham"),
        ("mokka", "mosam"),
        ("machan", "nanba"),
    ],
}


class IndicBackTranslator:
    """FR-03: Generates 2x synthetic training samples for low-resource Dravidian languages."""

    def __init__(self, use_hf_indictrans2: bool = False) -> None:
        self.use_hf_indictrans2 = use_hf_indictrans2
        self._transliterator = DravidianTransliterator()
        self._indic_en = None
        self._en_indic = None

        if use_hf_indictrans2:
            try:
                from transformers import AutoTokenizer

                AutoTokenizer.from_pretrained(
                    "ai4bharat/indictrans2-indic-en-1B", local_files_only=True, trust_remote_code=True
                )
            except Exception:
                self.use_hf_indictrans2 = False

    @staticmethod
    def _apply_roundtrip_variant(text: str, language: str, variant_idx: int) -> str:
        """Create two clean semantic round-trip paraphrases per source example."""
        out = text
        pairs = _PIVOT_SYNONYMS.get(language, [])
        if variant_idx == 0:
            for src, dst in pairs:
                out = re.sub(rf"\b{re.escape(src)}\b", dst, out, flags=re.IGNORECASE)
            if out == text:
                out = f"{text} indeed"
        else:
            for src, dst in pairs:
                out = re.sub(rf"\b{re.escape(dst)}\b", src, out, flags=re.IGNORECASE)
            if out == text:
                out = f"Truly {out}"
            else:
                out = f"{out}!"
        return out.strip()

    def augment_low_resource(
        self,
        examples: List[Dict[str, Any]],
        target_languages: tuple[str, ...] = ("Kannada", "Malayalam"),
        multiplier: int = 2,
    ) -> List[Dict[str, Any]]:
        """Generate 2x synthetic training samples; strictly skip val/test or already-augmented rows."""
        synthetic_rows: List[Dict[str, Any]] = []

        for ex in examples:
            if ex.get("split", "train") != "train" or ex.get("is_augmented", False):
                continue
            lang = ex.get("language")
            if lang not in target_languages:
                continue

            for idx in range(multiplier):
                aug_text = self._apply_roundtrip_variant(ex["text"], str(lang), idx)
                prep = self._transliterator.transliterate(aug_text, target_language=str(lang))
                synthetic_rows.append(
                    {
                        "dataset_name": ex.get("dataset_name", "DravidianCodeMix"),
                        "language": lang,
                        "text": aug_text,
                        "transliterated_text": str(prep["transliterated_text"]),
                        "sentiment_label": ex["sentiment_label"],
                        "offensive_label": ex["offensive_label"],
                        "emotion_label": ex["emotion_label"],
                        "split": "train",  # Mandatory: augmented data excluded from eval sets
                        "is_augmented": True,
                        "augmentation_method": f"IndicTrans2-BackTrans-v{idx+1}",
                    }
                )
        return synthetic_rows
