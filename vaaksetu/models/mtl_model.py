"""PyTorch Multi-Task Learning (MTL) model for Sentiment, Offensive, and Emotion analysis."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from vaaksetu.config import EMOTION_LABELS, MAX_SEQ_LENGTH, SENTIMENT_LABELS

LEXICAL_DIM = 2048


_NEGATION_TOKENS = {
    "not", "no", "never", "neither", "cant", "can't", "dont", "don't", "didn't",
    "didnt", "isn't", "isnt", "wasn't", "wasnt", "ledu", "leedu", "kaadu", "kadu",
    "illa", "illai", "illda", "beda", "illae", "bagoledu", "baledhu", "baaledu",
    "chennagilla", "channagilla", "kollilla", "nannayittilla", "assalu",
}


def extract_lexical_ngram_vector(text: str, dim: int = LEXICAL_DIM) -> torch.Tensor:
    """Build a normalized L2 bag-of-word-and-char-ngram tensor with negation awareness."""
    vec = torch.zeros(dim, dtype=torch.float32)
    cleaned = text.lower().strip()
    if not cleaned:
        return vec

    words = re.findall(r"[\w#@']+", cleaned)
    features: List[Tuple[str, float]] = []
    has_neg = any(w in _NEGATION_TOKENS or w.endswith(("oledu", "aledu", "illa")) for w in words)

    for idx_w, w in enumerate(words):
        is_neg_ctx = has_neg and (
            (idx_w > 0 and words[idx_w - 1] in _NEGATION_TOKENS)
            or (idx_w + 1 < len(words) and words[idx_w + 1] in _NEGATION_TOKENS)
        )
        prefix = "neg_w:" if is_neg_ctx else "w:"
        features.append((f"{prefix}{w}", 1.7))
        padded = f"^{w}$"
        for n in (3, 4, 5):
            if len(padded) >= n:
                for i in range(len(padded) - n + 1):
                    features.append((f"c{n}:{padded[i:i+n]}", 0.55))
    for i in range(len(words) - 1):
        features.append((f"bg:{words[i]}_{words[i+1]}", 1.35))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=4).digest()
        idx = int.from_bytes(digest, "little") % dim
        vec[idx] += weight

    norm = torch.norm(vec, p=2)
    if norm > 0:
        vec = vec / norm
    return vec


class SelfAttentionBlock(nn.Module):
    """Lightweight Transformer encoder block returning per-head attention probabilities."""

    def __init__(self, hidden_dim: int = 128, num_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, key_padding_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_weights = self.attn(
            x,
            x,
            x,
            key_padding_mask=key_padding_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        x = self.norm1(x + self.drop(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.drop(ffn_out))
        return x, attn_weights


class VaakSetuMTLModel(nn.Module):
    """Shared encoder + 3 lightweight task heads (Sentiment, Offensive, Emotion)."""

    def __init__(
        self,
        vocab_size: int = 2048,
        hidden_dim: int = 64,
        num_heads: int = 4,
        max_length: int = MAX_SEQ_LENGTH,
        backbone_name: str = "google/muril-base-cased",
        use_pretrained: bool = False,
        dropout: float = 0.12,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone_name
        self.hidden_dim = hidden_dim
        self.max_length = max_length
        self.hf_encoder = None

        if use_pretrained:
            try:
                from transformers import AutoModel

                self.hf_encoder = AutoModel.from_pretrained(
                    backbone_name, local_files_only=True, output_attentions=True
                )
                enc_dim = int(self.hf_encoder.config.hidden_size)
                self.hf_proj = nn.Linear(enc_dim, hidden_dim)
            except Exception:
                self.hf_encoder = None
                self.hf_proj = None
        else:
            self.hf_proj = None

        self.token_emb = nn.Embedding(vocab_size, hidden_dim, padding_idx=0)
        self.pos_emb = nn.Embedding(max_length, hidden_dim)
        self.emb_drop = nn.Dropout(dropout)

        self.block1 = SelfAttentionBlock(hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout)

        self.attn_pool = nn.Linear(hidden_dim, 1)
        self.lexical_proj = nn.Sequential(
            nn.Linear(LEXICAL_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )

        # SRS Section 2.2: 3 task heads
        self.sentiment_head = nn.Linear(hidden_dim, len(SENTIMENT_LABELS))  # 4-class + Softmax
        self.offensive_head = nn.Linear(hidden_dim, 1)  # Binary + Sigmoid
        self.emotion_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, len(EMOTION_LABELS)),
        )  # 6-class + Softmax

    def encode(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        lexical_vecs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run shared encoder and return (shared_repr [B, H], token_attention [B, L])."""
        bsz, full_seq_len = input_ids.shape
        # Trim trailing padding for O(L^2) attention speedup while preserving full output width
        active_max = int(attention_mask.sum(dim=1).max().item()) if full_seq_len > 0 else 1
        active_max = max(1, min(full_seq_len, active_max))
        ids_trim = input_ids[:, :active_max]
        mask_trim = attention_mask[:, :active_max]

        if self.hf_encoder is not None and self.hf_proj is not None:
            out = self.hf_encoder(input_ids=ids_trim, attention_mask=mask_trim)
            seq_hidden = self.hf_proj(out.last_hidden_state)
            last_attn = out.attentions[-1].mean(dim=1)[:, 0, :]
            token_scores = last_attn * mask_trim.float()
        else:
            positions = torch.arange(active_max, device=input_ids.device).unsqueeze(0).expand(bsz, active_max)
            x = self.emb_drop(self.token_emb(ids_trim) + self.pos_emb(positions))
            key_pad_mask = mask_trim == 0
            seq_hidden, attn_matrix = self.block1(x, key_pad_mask)
            # Combine CLS-row attention and learned pooling energy for interpretable heatmap
            cls_attn = attn_matrix[:, 0, :]
            pool_scores = self.attn_pool(seq_hidden).squeeze(-1)
            pool_scores = pool_scores.masked_fill(key_pad_mask, -1e9)
            pool_weights = F.softmax(pool_scores, dim=-1)
            token_scores = 0.5 * cls_attn + 0.5 * pool_weights

        mask_f = mask_trim.float().unsqueeze(-1)
        attn_weights_norm = token_scores / (token_scores.sum(dim=-1, keepdim=True) + 1e-8)
        seq_pooled = (seq_hidden * attn_weights_norm.unsqueeze(-1) * mask_f).sum(dim=1)

        if active_max < full_seq_len:
            pad_attn = torch.zeros((bsz, full_seq_len - active_max), device=input_ids.device)
            attn_weights_full = torch.cat([attn_weights_norm, pad_attn], dim=1)
        else:
            attn_weights_full = attn_weights_norm

        if lexical_vecs is None:
            lexical_vecs = torch.zeros((bsz, LEXICAL_DIM), device=input_ids.device)
        lex_repr = self.lexical_proj(lexical_vecs)
        shared = self.fusion(torch.cat([seq_pooled, lex_repr], dim=-1))
        return shared, attn_weights_full

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        lexical_vecs: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Single forward pass producing logits, probabilities, and token attentions."""
        shared, token_attention = self.encode(input_ids, attention_mask, lexical_vecs)

        sent_logits = self.sentiment_head(shared)
        off_logit = self.offensive_head(shared).squeeze(-1)
        emo_logits = self.emotion_head(shared)

        return {
            "shared_repr": shared,
            "token_attention": token_attention,
            "sentiment_logits": sent_logits,
            "sentiment_probs": F.softmax(sent_logits, dim=-1),
            "offensive_logit": off_logit,
            "offensive_prob": torch.sigmoid(off_logit),
            "emotion_logits": emo_logits,
            "emotion_probs": F.softmax(emo_logits, dim=-1),
        }


def compute_mtl_loss(
    outputs: Dict[str, torch.Tensor],
    sentiment_targets: torch.Tensor,
    offensive_targets: torch.Tensor,
    emotion_targets: torch.Tensor,
    alpha: float = 1.0,
    beta: float = 0.9,
    gamma: float = 1.1,
    sentiment_weights: Optional[torch.Tensor] = None,
    emotion_weights: Optional[torch.Tensor] = None,
    offensive_pos_weight: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Compute weighted MTL loss L_total = alpha*L_sent + beta*L_off + gamma*L_emo."""
    l_sent = F.cross_entropy(
        outputs["sentiment_logits"], sentiment_targets, weight=sentiment_weights
    )
    l_off = F.binary_cross_entropy_with_logits(
        outputs["offensive_logit"], offensive_targets.float(), pos_weight=offensive_pos_weight
    )
    l_emo = F.cross_entropy(
        outputs["emotion_logits"], emotion_targets, weight=emotion_weights
    )
    total = alpha * l_sent + beta * l_off + gamma * l_emo
    return total, {
        "total": float(total.item()),
        "sentiment": float(l_sent.item()),
        "offensive": float(l_off.item()),
        "emotion": float(l_emo.item()),
    }
