#!/usr/bin/env python3
"""
analyze_pilot_v14.py — Статистическая проверка пререгистрированных гипотез (H0 vs H1)
по итогам пилотного прогона (Этап 2, протокол v1.4 / SPEC.md v1.4.1).

Выполняет:
1. Загрузку сбалансированных шардов Корпуса А (`shard_corpA_*.parquet`) и таблицы
   подтверждённых совпадений (`matches_validated.parquet`).
2. Агрегацию лучших совпадений на уровне фрагментов (`chunk_id`) с учётом всех
   нулевых фрагментов (где совпадений выше порога не найдено).
3. Проверку первой части гипотезы (сравнение `exp_fiction` vs `ctrl_nonfiction`):
   - Точный тест Фишера (Fisher's Exact Test) по доле валидных, хронологически новых
     попаданий (`S_mech >= tau_mech`, `K_nov > 0`, `reranker_score >= tau_rerank`) + Odds Ratio;
   - Двусторонний критерий Манна — Уитни (Mann–Whitney U) по полному распределению
     Foresight Index (`FI = S_mech * K_nov`) + рангово-бисериальная корреляция (эффект).
4. Проверку второй части альтернативной гипотезы H1 (внутри `exp_fiction`):
   - Влияние профильного STEM-образования автора (`author_stem_bg`) на величину `S_mech`
     (критерий Манна — Уитни и точечно-бисериальная корреляция r).
5. Сохранение машиночитаемого отчёта `stage2_statistical_report.json`.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pyarrow.parquet as pq
from scipy import stats


def load_corpus_a_chunks(shards_dir: Path) -> Dict[str, Dict]:
    chunks: Dict[str, Dict] = {}
    for p in sorted(shards_dir.glob("shard_*.parquet")):
        tbl = pq.read_table(p)
        for row in tbl.to_pylist():
            stype = row.get("source_type")
            if stype in ("exp_fiction", "ctrl_nonfiction"):
                chunks[row["chunk_id"]] = {
                    "chunk_id": row["chunk_id"],
                    "doc_id": row["doc_id"],
                    "source_type": stype,
                    "author": row.get("author"),
                    "author_stem_bg": row.get("author_stem_bg"),
                    "pub_year": row.get("pub_year"),
                }
    return chunks


def run_statistical_analysis(
    matches_path: Path,
    shards_dir: Path,
    output_json: Path,
    tau_mech: float = 0.65,
    tau_rerank: float = 0.50,
    alpha: float = 0.05,
) -> Dict:
    chunks = load_corpus_a_chunks(shards_dir)
    if not chunks:
        raise RuntimeError(f"В директории {shards_dir} не найдено фрагментов Корпуса А (exp_fiction / ctrl_nonfiction).")

    # Для каждого chunk_id храним максимальные показатели среди всех кандидатов T2 > T1
    best_by_chunk: Dict[str, Dict[str, float]] = {
        cid: {"max_fi": 0.0, "max_s_mech": 0.0, "is_valid_hit": 0}
        for cid in chunks
    }

    matches_rows = pq.read_table(matches_path).to_pylist()
    for m in matches_rows:
        fcid = m["fiction_chunk_id"]
        if fcid not in best_by_chunk:
            continue
        s_mech = float(m.get("fidelity_score") or 0.0)
        k_nov = float(m.get("novelty_factor") or 0.0)
        r_score = float(m.get("reranker_score") or 0.0)
        fi = float(m.get("foresight_index") or (s_mech * k_nov))

        if fi > best_by_chunk[fcid]["max_fi"]:
            best_by_chunk[fcid]["max_fi"] = fi
        if s_mech > best_by_chunk[fcid]["max_s_mech"]:
            best_by_chunk[fcid]["max_s_mech"] = s_mech

        if s_mech >= tau_mech and k_nov > 0.0 and r_score >= tau_rerank:
            best_by_chunk[fcid]["is_valid_hit"] = 1

    exp_fi, ctrl_fi = [], []
    exp_hits, exp_total = 0, 0
    ctrl_hits, ctrl_total = 0, 0

    stem_s_mech: List[float] = []
    nonstem_s_mech: List[float] = []

    for cid, meta in chunks.items():
        agg = best_by_chunk[cid]
        if meta["source_type"] == "exp_fiction":
            exp_total += 1
            exp_hits += agg["is_valid_hit"]
            exp_fi.append(agg["max_fi"])

            if agg["max_s_mech"] > 0.0 and meta["author_stem_bg"] is not None:
                if bool(meta["author_stem_bg"]):
                    stem_s_mech.append(agg["max_s_mech"])
                else:
                    nonstem_s_mech.append(agg["max_s_mech"])
        else:
            ctrl_total += 1
            ctrl_hits += agg["is_valid_hit"]
            ctrl_fi.append(agg["max_fi"])

    if exp_total == 0 or ctrl_total == 0:
        raise RuntimeError("Для сравнения необходимы обе группы: exp_fiction и ctrl_nonfiction.")

    # 1. Точный тест Фишера (доля валидных попаданий)
    contingency = [
        [exp_hits, exp_total - exp_hits],
        [ctrl_hits, ctrl_total - ctrl_hits],
    ]
    odds_ratio, fisher_p = stats.fisher_exact(contingency, alternative="greater")

    # 2. Критерий Манна — Уитни по распределениям Foresight Index (FI)
    u_stat, mwu_p = stats.mannwhitneyu(exp_fi, ctrl_fi, alternative="greater")
    rank_biserial = float((2.0 * u_stat) / (exp_total * ctrl_total) - 1.0)

    # 3. Проверка корреляции S_mech с STEM-образованием автора (H1, часть 2)
    stem_result: Dict = {"available": False}
    if len(stem_s_mech) >= 5 and len(nonstem_s_mech) >= 5:
        u_stem, p_stem = stats.mannwhitneyu(stem_s_mech, nonstem_s_mech, alternative="greater")
        y_bin = np.array([1] * len(stem_s_mech) + [0] * len(nonstem_s_mech), dtype=float)
        x_val = np.array(stem_s_mech + nonstem_s_mech, dtype=float)
        r_pb, r_p = stats.pointbiserialr(y_bin, x_val)
        stem_result = {
            "available": True,
            "n_stem": len(stem_s_mech),
            "n_nonstem": len(nonstem_s_mech),
            "mean_s_mech_stem": round(float(np.mean(stem_s_mech)), 4),
            "mean_s_mech_nonstem": round(float(np.mean(nonstem_s_mech)), 4),
            "point_biserial_r": round(float(r_pb), 4),
            "point_biserial_p": float(r_p),
            "mann_whitney_p": float(p_stem),
        }

    reject_h0 = bool(fisher_p <= alpha and mwu_p <= alpha)
    verdict = (
        "REJECT H0 -> SUPPORT H1 (статистически значимый избыток валидных прозрений в НФ)"
        if reject_h0
        else "FAIL TO REJECT H0 (значимых отличий от контрольной прозы не обнаружено)"
    )

    report = {
        "parameters": {
            "tau_mech": tau_mech,
            "tau_rerank": tau_rerank,
            "alpha": alpha,
        },
        "cohort_summary": {
            "exp_fiction": {
                "total_chunks": exp_total,
                "valid_hits": exp_hits,
                "hit_rate": round(exp_hits / exp_total, 6),
                "mean_fi": round(float(np.mean(exp_fi)), 6),
                "p95_fi": round(float(np.percentile(exp_fi, 95)), 6),
            },
            "ctrl_nonfiction": {
                "total_chunks": ctrl_total,
                "valid_hits": ctrl_hits,
                "hit_rate": round(ctrl_hits / ctrl_total, 6),
                "mean_fi": round(float(np.mean(ctrl_fi)), 6),
                "p95_fi": round(float(np.percentile(ctrl_fi, 95)), 6),
            },
        },
        "hypothesis_tests": {
            "fisher_exact": {
                "odds_ratio": round(float(odds_ratio), 4),
                "p_value": float(fisher_p),
            },
            "mann_whitney_fi": {
                "u_statistic": float(u_stat),
                "rank_biserial_r": round(rank_biserial, 4),
                "p_value": float(mwu_p),
            },
            "author_stem_correlation": stem_result,
        },
        "verdict": verdict,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== ИТОГИ СТАТИСТИЧЕСКОГО АНАЛИЗА (ЭТАП 2) ===")
    print(f"exp_fiction:     {exp_hits}/{exp_total} ({exp_hits / exp_total:.3%}), mean FI = {np.mean(exp_fi):.4f}")
    print(f"ctrl_nonfiction: {ctrl_hits}/{ctrl_total} ({ctrl_hits / ctrl_total:.3%}), mean FI = {np.mean(ctrl_fi):.4f}")
    print(f"Fisher Exact Test: OR = {odds_ratio:.3f}, p = {fisher_p:.4e}")
    print(f"Mann-Whitney U:    r_rb = {rank_biserial:.3f}, p = {mwu_p:.4e}")
    if stem_result["available"]:
        print(
            f"STEM Background:   mean S_mech STEM={stem_result['mean_s_mech_stem']} vs "
            f"Non-STEM={stem_result['mean_s_mech_nonstem']} (r={stem_result['point_biserial_r']}, p={stem_result['mann_whitney_p']:.4e})"
        )
    print(f"ВЕРДИКТ: {verdict}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Statistical Hypothesis Testing (H0 vs H1)")
    parser.add_argument("--matches", type=Path, required=True, help="Путь к matches_validated.parquet")
    parser.add_argument("--shards-dir", type=Path, required=True, help="Директория с shard_corpA_*.parquet")
    parser.add_argument("--output", type=Path, default=Path("stage2_statistical_report.json"))
    parser.add_argument("--tau-mech", type=float, default=0.65)
    parser.add_argument("--tau-rerank", type=float, default=0.50)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()

    run_statistical_analysis(
        matches_path=args.matches,
        shards_dir=args.shards_dir,
        output_json=args.output,
        tau_mech=args.tau_mech,
        tau_rerank=args.tau_rerank,
        alpha=args.alpha,
    )


if __name__ == "__main__":
    main()
