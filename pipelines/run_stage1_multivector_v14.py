"""
Скрипт валидации и калибровки мультивекторного пайплайна Speculative-to-Real (v1.4).
Реализует:
1. Покомпонентное кодирование 4 слотов (purpose, environment, working_principle, limits) через BAAI/bge-m3.
2. Расчёт S_mech с жёсткой защитой от ловушки null:
   - Принудительное обнуление S_mech = 0.0, если отсутствует working_principle.
   - Фиксированный знаменатель весов (sum(w_i) = 1.0), без нормировки на непустые поля.
3. Вторичный реранкинг кандидатов через BAAI/bge-reranker-v2-m3.
4. Калибровку порогов по кривой Precision-Recall и расчёт ранговой корреляции Спирмена с эталоном.

Зависимости:
pip install sentence-transformers scikit-learn scipy pandas numpy
"""

import json
import argparse
from pathlib import Path
from typing import Dict, Optional
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, CrossEncoder
from sklearn.metrics import precision_recall_curve, roc_auc_score
from scipy.stats import spearmanr


WEIGHTS = {
    "purpose": 0.15,
    "environment": 0.35,
    "working_principle": 0.35,
    "limits": 0.15,
}


def compute_protected_multivector_s_mech(
    vecs_a: Dict[str, Optional[np.ndarray]],
    vecs_b: Dict[str, Optional[np.ndarray]],
) -> Dict[str, float]:
    """
    Вычисляет покомпонентные dot-product сходства и итоговый S_mech
    с защитой от завышения на неполных (null) описаниях.
    """
    # Защита 1: обязательное наличие причинно-следственной механики у обоих концептов
    if vecs_a.get("working_principle") is None or vecs_b.get("working_principle") is None:
        return {
            "s_purpose": 0.0,
            "s_environment": 0.0,
            "s_working_principle": 0.0,
            "s_limits": 0.0,
            "s_mech": 0.0,
        }

    slot_scores = {}
    total_score = 0.0

    # Защита 2: фиксированный знаменатель sum(w_i) = 1.0 (пропущенный слот = 0.0)
    for slot, weight in WEIGHTS.items():
        va = vecs_a.get(slot)
        vb = vecs_b.get(slot)
        if va is not None and vb is not None:
            sim = float(max(0.0, np.dot(va, vb)))
        else:
            sim = 0.0
        slot_scores[f"s_{slot}"] = round(sim, 4)
        total_score += weight * sim

    slot_scores["s_mech"] = round(total_score, 4)
    return slot_scores


def encode_slots(embedder: SentenceTransformer, concept: Dict[str, Optional[str]]) -> Dict[str, Optional[np.ndarray]]:
    result: Dict[str, Optional[np.ndarray]] = {}
    for slot in WEIGHTS:
        text = concept.get(slot)
        if text is not None and str(text).strip():
            result[slot] = embedder.encode(str(text).strip(), normalize_embeddings=True)
        else:
            result[slot] = None
    return result


def format_for_reranker(concept: Dict[str, Optional[str]]) -> str:
    parts = []
    for slot in ["purpose", "environment", "working_principle", "limits"]:
        val = concept.get(slot)
        parts.append(f"{slot}: {val if val else 'null'}")
    return " | ".join(parts)


def run_multivector_calibration(
    sanity_path: str,
    gold_path: str,
    blind_path: str,
    embedder_name: str = "BAAI/bge-m3",
    reranker_name: str = "BAAI/bge-reranker-v2-m3",
    use_reranker: bool = True,
    target_recall: float = 0.90,
):
    print(f"[1/3] Загрузка эмбеддера {embedder_name}...")
    embedder = SentenceTransformer(embedder_name)

    reranker = None
    if use_reranker:
        print(f"[2/3] Загрузка кросс-энкодера {reranker_name}...")
        reranker = CrossEncoder(reranker_name)

    # --- A. Проверка на синтетическом наборе (Sanity Check) ---
    if Path(sanity_path).exists():
        print("\n--- Sanity Check (Multi-Vector + Null Protection) ---")
        records = [json.loads(line) for line in Path(sanity_path).read_text(encoding="utf-8").splitlines() if line.strip()]
        rerank_pairs = []
        rows_syn = []

        for rec in records:
            # Адаптация полей из шаблона (поддержка как 4-слотового формата v1.4, так и v1.3)
            fic_ext = rec["fiction_extracted"]
            sci_ext = rec["science_extracted"]

            fic_slots = {
                "purpose": fic_ext.get("purpose") or fic_ext.get("entity"),
                "environment": fic_ext.get("environment") or fic_ext.get("domain"),
                "working_principle": fic_ext.get("working_principle") or fic_ext.get("mechanism"),
                "limits": fic_ext.get("limits"),
            }
            sci_slots = {
                "purpose": sci_ext.get("purpose") or sci_ext.get("entity"),
                "environment": sci_ext.get("environment") or sci_ext.get("domain"),
                "working_principle": sci_ext.get("working_principle") or sci_ext.get("mechanism"),
                "limits": sci_ext.get("limits"),
            }

            va = encode_slots(embedder, fic_slots)
            vb = encode_slots(embedder, sci_slots)
            scores = compute_protected_multivector_s_mech(va, vb)
            scores["pair_id"] = rec["pair_id"]
            scores["split"] = rec["split"]
            rows_syn.append(scores)
            rerank_pairs.append((format_for_reranker(fic_slots), format_for_reranker(sci_slots)))

        if reranker is not None and rerank_pairs:
            rr_scores = reranker.predict(rerank_pairs)
            for row, r_sc in zip(rows_syn, rr_scores):
                row["rerank_score"] = round(float(r_sc), 4)

        df_syn = pd.DataFrame(rows_syn)
        print(df_syn[["pair_id", "split", "s_mech"] + (["rerank_score"] if reranker else [])].to_string(index=False))

    # --- B. Калибровка порогов на 30 эталонных парах ---
    if Path(gold_path).exists() and Path(blind_path).exists():
        print("\n--- Калибровка мультивекторного скоринга на эталоне (Этап 0) ---")
        df_gold = pd.read_csv(gold_path, sep=";")
        df_blind = pd.read_csv(blind_path, sep=";")
        df = pd.merge(df_blind, df_gold[["pair_id", "ref_S_mech", "category"]], on="pair_id")

        eval_rows = []
        rr_pairs_30 = []
        for _, row in df.iterrows():
            # В эталонной таблице механизм подаётся в working_principle, если не разбито на 4 колонки
            fic_slots = {
                "purpose": row.get("fiction_purpose", row["fiction_mechanism_summary"]),
                "environment": row.get("fiction_environment", row["fiction_mechanism_summary"]),
                "working_principle": row.get("fiction_working_principle", row["fiction_mechanism_summary"]),
                "limits": row.get("fiction_limits", None),
            }
            sci_slots = {
                "purpose": row.get("science_purpose", row["science_mechanism_summary"]),
                "environment": row.get("science_environment", row["science_mechanism_summary"]),
                "working_principle": row.get("science_working_principle", row["science_mechanism_summary"]),
                "limits": row.get("science_limits", None),
            }
            va = encode_slots(embedder, fic_slots)
            vb = encode_slots(embedder, sci_slots)
            sc = compute_protected_multivector_s_mech(va, vb)
            sc["pair_id"] = row["pair_id"]
            eval_rows.append(sc)
            rr_pairs_30.append((format_for_reranker(fic_slots), format_for_reranker(sci_slots)))

        df_scores = pd.DataFrame(eval_rows)
        if reranker is not None and rr_pairs_30:
            df_scores["rerank_score"] = np.round(reranker.predict(rr_pairs_30), 4)

        df_merged = pd.merge(df, df_scores, on="pair_id")
        y_true = (df_merged["ref_S_mech"] >= 0.50).astype(int).values
        y_pred = df_merged["s_mech"].values

        rho, p_val = spearmanr(df_merged["ref_S_mech"], df_merged["s_mech"])
        auc = roc_auc_score(y_true, y_pred)
        precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred)
        valid_idxs = np.where(recalls[:-1] >= target_recall)[0]
        tau_mech = float(thresholds[valid_idxs[-1]]) if len(valid_idxs) > 0 else 0.50

        print(f"  Spearman rho (vs Expert ref_S_mech): {rho:.4f} (p = {p_val:.4e})")
        print(f"  ROC-AUC (бинарная классификация совпадений): {auc:.4f}")
        print(f"  Калиброванный порог tau_mech (Recall >= {target_recall:.2f}): {tau_mech:.4f}")

        if reranker is not None:
            rho_rr, _ = spearmanr(df_merged["ref_S_mech"], df_merged["rerank_score"])
            auc_rr = roc_auc_score(y_true, df_merged["rerank_score"].values)
            print(f"  [Reranker] Spearman rho: {rho_rr:.4f} | ROC-AUC: {auc_rr:.4f}")

        df_merged.to_csv("stage1_multivector_calibration.csv", sep=";", index=False, encoding="utf-8-sig")
        print("  Результаты сохранены в stage1_multivector_calibration.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Калибровка мультивекторного пайплайна v1.4")
    parser.add_argument("--sanity", default="sanity_check_template.jsonl")
    parser.add_argument("--gold", default="stage0_gold_reference.csv")
    parser.add_argument("--blind", default="stage0_blind_annotation_sheet.csv")
    parser.add_argument("--embedder", default="BAAI/bge-m3")
    parser.add_argument("--reranker", default="BAAI/bge-reranker-v2-m3")
    parser.add_argument("--no-reranker", action="store_true", help="Отключить кросс-энкодер для быстрого прогона")
    args = parser.parse_args()

    run_multivector_calibration(
        sanity_path=args.sanity,
        gold_path=args.gold,
        blind_path=args.blind,
        embedder_name=args.embedder,
        reranker_name=args.reranker,
        use_reranker=not args.no_reranker,
    )
