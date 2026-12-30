"""WordPiece-compatible tokenizer with max sequence length 128 for MuRIL/IndicBERT."""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List, Optional

import torch

from vaaksetu.config import MAX_SEQ_LENGTH


class VaakSetuTokenizer:
    """Wraps HuggingFace MuRIL/IndicBERT WordPiece or deterministic offline subword tokenizer."""

    VOCAB_SIZE = 2048
    PAD_ID = 0
    CLS_ID = 2
    SEP_ID = 3
    UNK_ID = 1

    def __init__(
        self,
        pretrained_name: str = "google/muril-base-cased",
        max_length: int = MAX_SEQ_LENGTH,
        use_pretrained: bool = False,
    ) -> None:
        self.pretrained_name = pretrained_name
        self.max_length = min(max_length, MAX_SEQ_LENGTH)
        self.hf_tokenizer = None

        if use_pretrained:
            try:
                from transformers import AutoTokenizer

                self.hf_tokenizer = AutoTokenizer.from_pretrained(
                    pretrained_name, local_files_only=True
                )
            except Exception:
                self.hf_tokenizer = None

    @staticmethod
    def _stable_hash(token: str, vocab_size: int) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        val = int.from_bytes(digest, "little")
        return 4 + (val % (vocab_size - 4))

    def _split_subwords(self, word: str) -> List[str]:
        if len(word) <= 6 or word.startswith(("#", "@")):
            return [word]
        # Deterministic WordPiece-like prefix/suffix split for Dravidian agglutinative words
        chunks: List[str] = []
        idx = 0
        step = 5
        while idx < len(word):
            part = word[idx : idx + step]
            chunks.append(part if idx == 0 else f"##{part}")
            idx += step
        return chunks[:4]

    def tokenize_with_alignment(self, text: str) -> Dict[str, object]:
        """Return subword tokens, input_ids, attention_mask, and display tokens up to 128."""
        if self.hf_tokenizer is not None:
            encoded = self.hf_tokenizer(
                text,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt",
            )
            ids = encoded["input_ids"][0].tolist()
            mask = encoded["attention_mask"][0].tolist()
            active_len = sum(mask)
            tokens = self.hf_tokenizer.convert_ids_to_tokens(ids[:active_len])
            return {
                "tokens": tokens,
                "input_ids": encoded["input_ids"],
                "attention_mask": encoded["attention_mask"],
                "active_length": active_len,
            }

        raw_words = re.findall(r"[\w\u0900-\u0D7F#@']+|[.,!?;:\-]+|\S", text.strip())
        subwords: List[str] = ["[CLS]"]
        for word in raw_words:
            for sub in self._split_subwords(word.lower()):
                if len(subwords) >= self.max_length - 1:
                    break
                subwords.append(sub)
            if len(subwords) >= self.max_length - 1:
                break
        subwords.append("[SEP]")

        ids = [self.CLS_ID]
        for tok in subwords[1:-1]:
            ids.append(self._stable_hash(tok, self.VOCAB_SIZE))
        ids.append(self.SEP_ID)

        active_len = len(ids)
        pad_len = self.max_length - active_len
        mask = [1] * active_len + [0] * pad_len
        ids = ids + [self.PAD_ID] * pad_len

        return {
            "tokens": subwords,
            "input_ids": torch.tensor([ids], dtype=torch.long),
            "attention_mask": torch.tensor([mask], dtype=torch.long),
            "active_length": active_len,
        }

    def batch_encode(self, texts: List[str]) -> Dict[str, torch.Tensor]:
        """Encode a batch of texts into padded tensors of shape [B, max_length]."""
        all_ids: List[torch.Tensor] = []
        all_masks: List[torch.Tensor] = []
        for text in texts:
            enc = self.tokenize_with_alignment(text)
            all_ids.append(enc["input_ids"])  # type: ignore[arg-type]
            all_masks.append(enc["attention_mask"])  # type: ignore[arg-type]
        return {
            "input_ids": torch.cat(all_ids, dim=0),
            "attention_mask": torch.cat(all_masks, dim=0),
        }
