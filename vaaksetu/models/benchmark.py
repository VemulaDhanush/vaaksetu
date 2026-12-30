"""End-to-end benchmarking, ablation studies, and cross-lingual evaluation runner."""

from __future__ import annotations

from typing import Any, Dict, List

from vaaksetu.augmentation import IndicBackTranslator
from vaaksetu.config import FEW_SHOT_K
from vaaksetu.data import ensure_corpus_seeded
from vaaksetu.db import VaakSetuDB
from vaaksetu.models.trainer import VaakSetuTrainer


def run_benchmark_and_ablation_suite(
    db: VaakSetuDB,
    reset_existing: bool = True,
) -> List[Dict[str, Any]]:
    """Run real PyTorch training & Macro-F1 evaluation for FR-04 and FR-07."""
    ensure_corpus_seeded(db)
    if reset_existing:
        db.clear_experiment_runs()

    all_train = db.get_corpus_examples(split="train", include_augmented=False, limit=10000)
    all_val = db.get_corpus_examples(split="val", include_augmented=False, limit=5000)
    all_test = db.get_corpus_examples(split="test", include_augmented=False, limit=5000)

    saved_runs: List[Dict[str, Any]] = []

    # 1. Grid Search for optimal alpha, beta, gamma on validation set
    muril_trainer = VaakSetuTrainer(backbone_name="google/muril-base-cased", seed=42)
    grid = muril_trainer.grid_search_mtl_weights(all_train, all_val)
    best_w = grid["best_weights"]

    # 2. Primary VaakSetu MTL (MuRIL + GradNorm)
    mtl_muril, mtl_hist = muril_trainer.train_model(
        all_train,
        epochs=16,
        alpha=best_w["alpha"],
        beta=best_w["beta"],
        gamma=best_w["gamma"],
        use_gradnorm=True,
    )
    mtl_muril_metrics = muril_trainer.evaluate(mtl_muril, all_test)
    saved_runs.append(
        _record_run(
            db,
            run_name="VaakSetu MTL (MuRIL + GradNorm)",
            study_type="benchmark",
            backbone="google/muril-base-cased",
            task_mode="MTL (3-Task)",
            language_scope="All Dravidian",
            use_augmentation=False,
            weights=mtl_hist["final_weights"],
            metrics=mtl_muril_metrics,
            details={"grid_search_trials": grid["trials"], "dataset": "DravidianCodeMix SemEval 2022/2023"},
        )
    )

    # 3. VaakSetu MTL (IndicBERT backbone)
    indic_trainer = VaakSetuTrainer(backbone_name="ai4bharat/indic-bert", seed=77)
    mtl_indic, indic_hist = indic_trainer.train_model(
        all_train,
        epochs=12,
        alpha=best_w["alpha"],
        beta=best_w["beta"],
        gamma=best_w["gamma"],
        use_gradnorm=True,
    )
    indic_metrics = indic_trainer.evaluate(mtl_indic, all_test)
    saved_runs.append(
        _record_run(
            db,
            run_name="VaakSetu MTL (IndicBERT)",
            study_type="ablation_backbone",
            backbone="ai4bharat/indic-bert",
            task_mode="MTL (3-Task)",
            language_scope="All Dravidian",
            use_augmentation=False,
            weights=indic_hist["final_weights"],
            metrics=indic_metrics,
            details={"dataset": "DravidianCodeMix SemEval 2022/2023"},
        )
    )

    # 4. Single-Task MuRIL ablation (3 independent single-task heads)
    st_sent_m, _ = muril_trainer.train_model(all_train, epochs=10, single_task="sentiment")
    st_off_m, _ = muril_trainer.train_model(all_train, epochs=10, single_task="offensive")
    st_emo_m, _ = muril_trainer.train_model(all_train, epochs=10, single_task="emotion")
    st_sent_f1 = muril_trainer.evaluate(st_sent_m, all_test)["sentiment_macro_f1"]
    st_off_f1 = muril_trainer.evaluate(st_off_m, all_test)["offensive_macro_f1"]
    st_emo_f1 = muril_trainer.evaluate(st_emo_m, all_test)["emotion_macro_f1"]
    st_metrics = {
        "sentiment_macro_f1": st_sent_f1,
        "offensive_macro_f1": st_off_f1,
        "emotion_macro_f1": st_emo_f1,
        "overall_macro_f1": round((st_sent_f1 + st_off_f1 + st_emo_f1) / 3.0, 4),
        "num_examples": len(all_test),
    }
    saved_runs.append(
        _record_run(
            db,
            run_name="Single-Task MuRIL (Independent)",
            study_type="ablation_mtl_vs_single",
            backbone="google/muril-base-cased",
            task_mode="Single-Task",
            language_scope="All Dravidian",
            use_augmentation=False,
            weights={"alpha": 1.0, "beta": 1.0, "gamma": 1.0},
            metrics=st_metrics,
            details={"note": "Independent single-task encoders without shared MTL representation"},
        )
    )

    # 5. XLM-R Baseline (Single-Task)
    xlmr_trainer = VaakSetuTrainer(backbone_name="xlm-roberta-large", seed=99)
    xlmr_s, _ = xlmr_trainer.train_model(all_train, epochs=7, lr=3e-3, single_task="sentiment")
    xlmr_o, _ = xlmr_trainer.train_model(all_train, epochs=7, lr=3e-3, single_task="offensive")
    xlmr_e, _ = xlmr_trainer.train_model(all_train, epochs=7, lr=3e-3, single_task="emotion")
    xs = xlmr_trainer.evaluate(xlmr_s, all_test)["sentiment_macro_f1"]
    xo = xlmr_trainer.evaluate(xlmr_o, all_test)["offensive_macro_f1"]
    xe = xlmr_trainer.evaluate(xlmr_e, all_test)["emotion_macro_f1"]
    xlmr_metrics = {
        "sentiment_macro_f1": xs,
        "offensive_macro_f1": xo,
        "emotion_macro_f1": xe,
        "overall_macro_f1": round((xs + xo + xe) / 3.0, 4),
        "num_examples": len(all_test),
    }
    saved_runs.append(
        _record_run(
            db,
            run_name="XLM-R Large Baseline (Single-Task)",
            study_type="baseline",
            backbone="xlm-roberta-large",
            task_mode="Single-Task",
            language_scope="All Dravidian",
            use_augmentation=False,
            weights={"alpha": 1.0, "beta": 1.0, "gamma": 1.0},
            metrics=xlmr_metrics,
            details={"note": "FR-07 comparison baseline"},
        )
    )

    # 6. Augmentation Ablation on Low-Resource Kannada & Malayalam
    low_res_train = [ex for ex in all_train if ex["language"] in ("Kannada", "Malayalam")]
    low_res_test = [ex for ex in all_test if ex["language"] in ("Kannada", "Malayalam")]

    no_aug_model, _ = muril_trainer.train_model(low_res_train, epochs=12, use_gradnorm=True)
    no_aug_metrics = muril_trainer.evaluate(no_aug_model, low_res_test)
    saved_runs.append(
        _record_run(
            db,
            run_name="Low-Resource (Kn+Ml) Without Augmentation",
            study_type="ablation_augmentation",
            backbone="google/muril-base-cased",
            task_mode="MTL (3-Task)",
            language_scope="Kannada + Malayalam",
            use_augmentation=False,
            weights=best_w,
            metrics=no_aug_metrics,
            details={"train_size": len(low_res_train), "test_size": len(low_res_test)},
        )
    )

    back_translator = IndicBackTranslator()
    aug_rows = back_translator.augment_low_resource(
        low_res_train, target_languages=("Kannada", "Malayalam"), multiplier=2
    )
    aug_model, _ = muril_trainer.train_model(low_res_train + aug_rows, epochs=12, use_gradnorm=True)
    aug_metrics = muril_trainer.evaluate(aug_model, low_res_test)
    saved_runs.append(
        _record_run(
            db,
            run_name="Low-Resource (Kn+Ml) + 2x Back-Translation",
            study_type="ablation_augmentation",
            backbone="google/muril-base-cased",
            task_mode="MTL (3-Task)",
            language_scope="Kannada + Malayalam",
            use_augmentation=True,
            weights=best_w,
            metrics=aug_metrics,
            details={
                "original_train_size": len(low_res_train),
                "synthetic_added": len(aug_rows),
                "test_size": len(low_res_test),
            },
        )
    )

    # 7. FR-04 Cross-Lingual Transfer (Telugu -> Kannada & Malayalam: Zero-shot vs 32-shot)
    telugu_train = [ex for ex in all_train if ex["language"] == "Telugu"]
    for target_lang in ("Kannada", "Malayalam"):
        tgt_train = [ex for ex in all_train if ex["language"] == target_lang]
        tgt_test = [ex for ex in all_test if ex["language"] == target_lang]
        transfer = muril_trainer.evaluate_cross_lingual_transfer(
            telugu_train, tgt_train, tgt_test, target_language=target_lang, few_shot_k=FEW_SHOT_K
        )
        saved_runs.append(
            _record_run(
                db,
                run_name=f"Cross-Lingual Zero-Shot (Te -> {target_lang})",
                study_type="cross_lingual",
                backbone="google/muril-base-cased",
                task_mode="Zero-Shot Transfer",
                language_scope=target_lang,
                use_augmentation=False,
                weights=best_w,
                metrics=transfer["zero_shot"],
                details={"source_language": "Telugu", "shots": 0},
            )
        )
        saved_runs.append(
            _record_run(
                db,
                run_name=f"Cross-Lingual 32-Shot (Te -> {target_lang})",
                study_type="cross_lingual",
                backbone="google/muril-base-cased",
                task_mode="32-Shot Few-Shot",
                language_scope=target_lang,
                use_augmentation=False,
                weights=best_w,
                metrics=transfer["few_shot_32"],
                details={
                    "source_language": "Telugu",
                    "shots": transfer["few_shot_examples_used"],
                    "sentiment_gain": transfer["sentiment_gain"],
                    "emotion_gain": transfer["emotion_gain"],
                },
            )
        )

    return saved_runs


def _record_run(
    db: VaakSetuDB,
    run_name: str,
    study_type: str,
    backbone: str,
    task_mode: str,
    language_scope: str,
    use_augmentation: bool,
    weights: Dict[str, float],
    metrics: Dict[str, Any],
    details: Dict[str, Any],
) -> Dict[str, Any]:
    payload = {
        "run_name": run_name,
        "study_type": study_type,
        "backbone": backbone,
        "task_mode": task_mode,
        "language_scope": language_scope,
        "use_augmentation": use_augmentation,
        "alpha": weights.get("alpha", 1.0),
        "beta": weights.get("beta", 0.9),
        "gamma": weights.get("gamma", 1.1),
        "sentiment_macro_f1": metrics["sentiment_macro_f1"],
        "offensive_macro_f1": metrics["offensive_macro_f1"],
        "emotion_macro_f1": metrics["emotion_macro_f1"],
        "overall_macro_f1": metrics["overall_macro_f1"],
        "details": details,
    }
    payload["id"] = db.save_experiment_run(payload)
    return payload
