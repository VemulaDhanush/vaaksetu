"""Training, GradNorm, grid search, cross-lingual transfer, and benchmark evaluation."""

from __future__ import annotations

import copy
import random
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from vaaksetu.config import (
    DEFAULT_MTL_WEIGHTS,
    EMOTION_LABELS,
    FEW_SHOT_K,
    MODEL_CHECKPOINT_PATH,
    OFFENSIVE_LABELS,
    SENTIMENT_LABELS,
)
from vaaksetu.models.mtl_model import (
    VaakSetuMTLModel,
    compute_mtl_loss,
    extract_lexical_ngram_vector,
)
from vaaksetu.preprocessing import DravidianTransliterator, VaakSetuTokenizer

SENTIMENT_TO_ID = {label: i for i, label in enumerate(SENTIMENT_LABELS)}
OFFENSIVE_TO_ID = {label: i for i, label in enumerate(OFFENSIVE_LABELS)}
EMOTION_TO_ID = {label: i for i, label in enumerate(EMOTION_LABELS)}


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class VaakSetuTrainer:
    """Trains and evaluates VaakSetu MTL, single-task, and cross-lingual models."""

    def __init__(
        self,
        backbone_name: str = "google/muril-base-cased",
        use_pretrained: bool = False,
        seed: int = 42,
    ) -> None:
        self.backbone_name = backbone_name
        self.use_pretrained = use_pretrained
        self.seed = seed
        set_seed(seed)
        self.transliterator = DravidianTransliterator()
        self.tokenizer = VaakSetuTokenizer(
            pretrained_name=backbone_name, use_pretrained=use_pretrained
        )

    def _prepare_tensors(
        self, examples: Sequence[Dict[str, Any]]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        texts: List[str] = []
        lex_list: List[torch.Tensor] = []
        sent_ids: List[int] = []
        off_ids: List[int] = []
        emo_ids: List[int] = []

        for ex in examples:
            orig = ex["text"]
            trans = ex.get("transliterated_text")
            if not trans:
                trans = str(self.transliterator.transliterate(orig, ex.get("language"))["transliterated_text"])
            combined = f"{orig} {trans}" if trans != orig else orig
            texts.append(combined)
            lex_list.append(extract_lexical_ngram_vector(combined))
            sent_ids.append(SENTIMENT_TO_ID[ex["sentiment_label"]])
            off_ids.append(OFFENSIVE_TO_ID[ex["offensive_label"]])
            emo_ids.append(EMOTION_TO_ID[ex["emotion_label"]])

        encoded = self.tokenizer.batch_encode(texts)
        return (
            encoded["input_ids"],
            encoded["attention_mask"],
            torch.stack(lex_list, dim=0),
            torch.tensor(sent_ids, dtype=torch.long),
            torch.tensor(off_ids, dtype=torch.long),
            torch.tensor(emo_ids, dtype=torch.long),
        )

    @staticmethod
    def _oversample_minority(examples: List[Dict[str, Any]], seed: int = 42) -> List[Dict[str, Any]]:
        """Oversample minority sentiment and emotion classes to address DravidianCodeMix imbalance."""
        if not examples:
            return examples
        rng = random.Random(seed)
        balanced = list(examples)

        sent_counts = Counter(ex["sentiment_label"] for ex in examples)
        max_sent = max(sent_counts.values())
        for label, cnt in sent_counts.items():
            if cnt < max_sent:
                pool = [ex for ex in examples if ex["sentiment_label"] == label]
                needed = min(max_sent - cnt, cnt * 2)
                for _ in range(needed):
                    balanced.append(rng.choice(pool))

        emo_counts = Counter(ex["emotion_label"] for ex in balanced)
        max_emo = max(emo_counts.values())
        for label, cnt in emo_counts.items():
            if cnt < max_emo:
                pool = [ex for ex in examples if ex["emotion_label"] == label]
                if pool:
                    needed = min(max_emo - cnt, max(2, cnt))
                    for _ in range(needed):
                        balanced.append(rng.choice(pool))

        rng.shuffle(balanced)
        return balanced

    @staticmethod
    def _compute_class_weights(
        sent_y: torch.Tensor, off_y: torch.Tensor, emo_y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        def _inv_weights(y: torch.Tensor, num_classes: int) -> torch.Tensor:
            counts = torch.bincount(y, minlength=num_classes).float().clamp(min=1.0)
            w = counts.sum() / (num_classes * counts)
            return torch.clamp(w, min=0.5, max=4.0)

        sent_w = _inv_weights(sent_y, len(SENTIMENT_LABELS))
        emo_w = _inv_weights(emo_y, len(EMOTION_LABELS))
        pos = float((off_y == 1).sum().item())
        neg = float((off_y == 0).sum().item())
        off_pos_w = torch.tensor(max(0.5, min(4.0, neg / max(1.0, pos))), dtype=torch.float32)
        return sent_w, off_pos_w, emo_w

    def train_model(
        self,
        train_examples: List[Dict[str, Any]],
        epochs: int = 16,
        lr: float = 8e-3,
        batch_size: int = 256,
        alpha: float = DEFAULT_MTL_WEIGHTS["alpha"],
        beta: float = DEFAULT_MTL_WEIGHTS["beta"],
        gamma: float = DEFAULT_MTL_WEIGHTS["gamma"],
        use_gradnorm: bool = False,
        oversample: bool = True,
        single_task: Optional[str] = None,
        base_model: Optional[VaakSetuMTLModel] = None,
    ) -> Tuple[VaakSetuMTLModel, Dict[str, Any]]:
        """Train an MTL or single-task PyTorch model and return (model, training_history)."""
        set_seed(self.seed)
        if base_model is None:
            model = VaakSetuMTLModel(
                backbone_name=self.backbone_name,
                use_pretrained=self.use_pretrained,
            )
        else:
            model = copy.deepcopy(base_model)

        data = self._oversample_minority(train_examples, self.seed) if oversample else list(train_examples)
        input_ids, attn_mask, lex_vecs, sent_y, off_y, emo_y = self._prepare_tensors(data)
        sent_w, off_pos_w, emo_w = self._compute_class_weights(sent_y, off_y, emo_y)

        if single_task == "sentiment":
            alpha, beta, gamma = 1.0, 0.0, 0.0
        elif single_task == "offensive":
            alpha, beta, gamma = 0.0, 1.0, 0.0
        elif single_task == "emotion":
            alpha, beta, gamma = 0.0, 0.0, 1.0

        task_weights = nn.Parameter(
            torch.tensor([max(alpha, 1e-4), max(beta, 1e-4), max(gamma, 1e-4)], dtype=torch.float32),
            requires_grad=use_gradnorm,
        )
        params = list(model.parameters()) + ([task_weights] if use_gradnorm else [])
        optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-2)

        model.train()
        n = input_ids.size(0)
        initial_losses: Optional[torch.Tensor] = None
        losses_history: List[Dict[str, float]] = []

        for epoch in range(epochs):
            perm = torch.randperm(n)
            epoch_loss = 0.0
            steps = 0
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                optimizer.zero_grad()
                out = model(input_ids[idx], attn_mask[idx], lex_vecs[idx])

                w_a = float(task_weights[0].item()) if single_task is None else alpha
                w_b = float(task_weights[1].item()) if single_task is None else beta
                w_g = float(task_weights[2].item()) if single_task is None else gamma

                total_loss, part_losses = compute_mtl_loss(
                    out,
                    sent_y[idx],
                    off_y[idx],
                    emo_y[idx],
                    alpha=w_a,
                    beta=w_b,
                    gamma=w_g,
                    sentiment_weights=sent_w,
                    emotion_weights=emo_w,
                    offensive_pos_weight=off_pos_w,
                )
                if initial_losses is None:
                    initial_losses = torch.tensor(
                        [
                            max(part_losses["sentiment"], 1e-4),
                            max(part_losses["offensive"], 1e-4),
                            max(part_losses["emotion"], 1e-4),
                        ]
                    )

                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                optimizer.step()

                if use_gradnorm and single_task is None:
                    with torch.no_grad():
                        cur = torch.tensor(
                            [
                                part_losses["sentiment"],
                                part_losses["offensive"],
                                part_losses["emotion"],
                            ]
                        )
                        rel_rates = cur / initial_losses
                        inv_rate = rel_rates / (rel_rates.mean() + 1e-8)
                        target_w = 3.0 * (inv_rate ** 0.5) / (inv_rate ** 0.5).sum()
                        task_weights.data.copy_(0.85 * task_weights.data + 0.15 * target_w)
                        task_weights.data.clamp_(min=0.2, max=2.5)

                epoch_loss += float(total_loss.item())
                steps += 1

            losses_history.append(
                {
                    "epoch": epoch + 1,
                    "loss": round(epoch_loss / max(1, steps), 4),
                    "alpha": round(float(task_weights[0].item()), 3),
                    "beta": round(float(task_weights[1].item()), 3),
                    "gamma": round(float(task_weights[2].item()), 3),
                }
            )

        return model, {
            "epochs": epochs,
            "final_weights": {
                "alpha": round(float(task_weights[0].item()), 3),
                "beta": round(float(task_weights[1].item()), 3),
                "gamma": round(float(task_weights[2].item()), 3),
            },
            "loss_history": losses_history,
        }

    def evaluate(
        self, model: VaakSetuMTLModel, test_examples: Sequence[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Evaluate Macro-F1 across Sentiment, Offensive, and Emotion tasks."""
        clean_test = [ex for ex in test_examples if not ex.get("is_augmented", False)]
        if not clean_test:
            return {
                "sentiment_macro_f1": 0.0,
                "offensive_macro_f1": 0.0,
                "emotion_macro_f1": 0.0,
                "overall_macro_f1": 0.0,
                "num_examples": 0,
            }

        input_ids, attn_mask, lex_vecs, sent_y, off_y, emo_y = self._prepare_tensors(clean_test)
        model.eval()
        with torch.no_grad():
            out = model(input_ids, attn_mask, lex_vecs)
            sent_pred = out["sentiment_probs"].argmax(dim=-1).cpu().numpy()
            off_pred = (out["offensive_prob"] >= 0.5).long().cpu().numpy()
            emo_pred = out["emotion_probs"].argmax(dim=-1).cpu().numpy()

        sent_f1 = float(f1_score(sent_y.numpy(), sent_pred, average="macro", zero_division=0))
        off_f1 = float(f1_score(off_y.numpy(), off_pred, average="macro", zero_division=0))
        emo_f1 = float(f1_score(emo_y.numpy(), emo_pred, average="macro", zero_division=0))
        overall = float((sent_f1 + off_f1 + emo_f1) / 3.0)

        return {
            "sentiment_macro_f1": round(sent_f1, 4),
            "offensive_macro_f1": round(off_f1, 4),
            "emotion_macro_f1": round(emo_f1, 4),
            "overall_macro_f1": round(overall, 4),
            "num_examples": len(clean_test),
        }

    def grid_search_mtl_weights(
        self,
        train_examples: List[Dict[str, Any]],
        val_examples: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Grid search over (alpha, beta, gamma) on validation set per SRS Section 2.3."""
        candidates = [
            (1.0, 1.0, 1.0),
            (1.0, 0.9, 1.2),
            (0.9, 0.9, 1.3),
        ]
        results = []
        best_cfg = candidates[0]
        best_score = -1.0
        best_model: Optional[VaakSetuMTLModel] = None

        for alpha, beta, gamma in candidates:
            model, _ = self.train_model(
                train_examples,
                epochs=8,
                alpha=alpha,
                beta=beta,
                gamma=gamma,
                use_gradnorm=False,
            )
            metrics = self.evaluate(model, val_examples)
            results.append({"alpha": alpha, "beta": beta, "gamma": gamma, **metrics})
            if metrics["overall_macro_f1"] > best_score:
                best_score = metrics["overall_macro_f1"]
                best_cfg = (alpha, beta, gamma)
                best_model = model

        return {
            "best_weights": {"alpha": best_cfg[0], "beta": best_cfg[1], "gamma": best_cfg[2]},
            "best_overall_macro_f1": round(best_score, 4),
            "trials": results,
            "best_model": best_model,
        }

    def evaluate_cross_lingual_transfer(
        self,
        telugu_train: List[Dict[str, Any]],
        target_train: List[Dict[str, Any]],
        target_test: List[Dict[str, Any]],
        target_language: str,
        few_shot_k: int = FEW_SHOT_K,
    ) -> Dict[str, Any]:
        """FR-04: Compare zero-shot (Telugu -> target) vs 32-shot few-shot fine-tuning."""
        telugu_model, _ = self.train_model(telugu_train, epochs=12, use_gradnorm=True)
        zero_shot_metrics = self.evaluate(telugu_model, target_test)

        # Sample up to 32 labelled non-augmented examples for few-shot transfer
        clean_target_train = [ex for ex in target_train if not ex.get("is_augmented", False)]
        rng = random.Random(self.seed)
        if len(clean_target_train) > few_shot_k:
            few_shot_pool = rng.sample(clean_target_train, few_shot_k)
        else:
            few_shot_pool = list(clean_target_train)

        few_shot_model, _ = self.train_model(
            few_shot_pool,
            epochs=8,
            lr=1.5e-3,
            oversample=True,
            base_model=telugu_model,
        )
        few_shot_metrics = self.evaluate(few_shot_model, target_test)

        return {
            "target_language": target_language,
            "few_shot_examples_used": len(few_shot_pool),
            "zero_shot": zero_shot_metrics,
            "few_shot_32": few_shot_metrics,
            "sentiment_gain": round(
                few_shot_metrics["sentiment_macro_f1"] - zero_shot_metrics["sentiment_macro_f1"], 4
            ),
            "emotion_gain": round(
                few_shot_metrics["emotion_macro_f1"] - zero_shot_metrics["emotion_macro_f1"], 4
            ),
        }


def save_checkpoint(model: VaakSetuMTLModel, path=MODEL_CHECKPOINT_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "backbone_name": model.backbone_name,
            "hidden_dim": model.hidden_dim,
            "max_length": model.max_length,
        },
        str(path),
    )


def load_checkpoint(path=MODEL_CHECKPOINT_PATH) -> Optional[VaakSetuMTLModel]:
    if not path.exists():
        return None
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    model = VaakSetuMTLModel(
        hidden_dim=payload.get("hidden_dim", 64),
        max_length=payload.get("max_length", 128),
        backbone_name=payload.get("backbone_name", "google/muril-base-cased"),
        use_pretrained=False,
    )
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
