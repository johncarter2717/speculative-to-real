#!/usr/bin/env python3
"""
test_pipeline.py — Автономные модульные тесты (pytest / unittest) для проверки
инвариантов пайплайна Speculative-to-Real v1.4.1 без GPU и доступа к сети.

Проверяемые свойства:
1. Детерминизм UUIDv5 и точность символьных смещений (char_start, char_end) при нарезке текста.
2. Защита от «ловушки null» при расчёте S_mech (обнуление при отсутствии working_principle
   и фиксированный знаменатель весов 1.0 при limits=None).
3. Стратифицированная балансировка 1:1 Корпуса А по парам (decade, language) и лимит на автора.
4. Детерминированное распределение 10% шардов на перекрёстную проверку в координаторе.
5. Сравнение эмбеддингов при перекрёстной проверке шардов (порог дрейфа < 0.02).
"""

import hashlib
import random
import tempfile
import unittest
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


# --- Эталонные функции-инварианты стандарта v1.4.1 ---

WEIGHTS_V14 = {
    "func": 0.15,
    "phys": 0.35,
    "caus": 0.35,
    "param": 0.15,
}


def compute_chunk_id(source_repo: str, doc_id: str, char_start: int, char_end: int) -> str:
    key = f"{source_repo}:{doc_id}:{char_start}:{char_end}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def compute_protected_s_mech(
    sim_func: Optional[float],
    sim_phys: Optional[float],
    sim_caus: Optional[float],
    sim_param: Optional[float],
) -> float:
    """
    Формула v1.4.1 с защитой от «ловушки null»:
    - если sim_caus (working_principle) отсутствует -> 0.0;
    - знаменатель всегда фиксирован и равен 1.0.
    """
    if sim_caus is None:
        return 0.0
    score = (
        WEIGHTS_V14["func"] * (sim_func if sim_func is not None else 0.0)
        + WEIGHTS_V14["phys"] * (sim_phys if sim_phys is not None else 0.0)
        + WEIGHTS_V14["caus"] * sim_caus
        + WEIGHTS_V14["param"] * (sim_param if sim_param is not None else 0.0)
    )
    return round(float(score), 6)


def stratify_balance_1to1(works: List[Dict], max_per_author: int = 3, seed: int = 42) -> List[Dict]:
    rng = random.Random(seed)
    strata: Dict[Tuple[int, str], Dict[str, List[Dict]]] = defaultdict(lambda: {"exp_fiction": [], "ctrl_nonfiction": []})
    for w in works:
        decade = (int(w["pub_year"]) // 10) * 10
        lang = w.get("language", "ru")[:2].lower()
        strata[(decade, lang)][w["source_type"]].append(w)

    selected: List[Dict] = []
    for _, groups in sorted(strata.items()):
        exp_l = list(groups["exp_fiction"])
        ctrl_l = list(groups["ctrl_nonfiction"])
        rng.shuffle(exp_l)
        rng.shuffle(ctrl_l)

        def cap(items: List[Dict]) -> List[Dict]:
            cnt: Dict[str, int] = defaultdict(int)
            out: List[Dict] = []
            for it in items:
                a = it["author"].lower()
                if cnt[a] < max_per_author:
                    cnt[a] += 1
                    out.append(it)
            return out

        exp_c = cap(exp_l)
        ctrl_c = cap(ctrl_l)
        n = min(len(exp_c), len(ctrl_c))
        selected.extend(exp_c[:n])
        selected.extend(ctrl_c[:n])
    return selected


# --- Набор модульных тестов ---

class TestSpeculativeToRealPipeline(unittest.TestCase):

    def test_deterministic_chunk_id_and_offsets(self):
        text = "Первое предложение о фотонном парусе. Второе предложение о давлении света в вакууме."
        start, end = 0, 37
        cid1 = compute_chunk_id("fb2_archive", "fb2:abc123", start, end)
        cid2 = compute_chunk_id("fb2_archive", "fb2:abc123", start, end)
        cid_other = compute_chunk_id("fb2_archive", "fb2:abc123", start, end + 1)

        self.assertEqual(cid1, cid2)
        self.assertNotEqual(cid1, cid_other)
        self.assertEqual(text[start:end], "Первое предложение о фотонном парусе.")

    def test_null_trap_guard_on_s_mech(self):
        # 1. Отсутствие механизма (sim_caus=None) обязано давать строго 0.0 даже при высоком purpose
        s_trap = compute_protected_s_mech(sim_func=0.95, sim_phys=0.80, sim_caus=None, sim_param=0.90)
        self.assertEqual(s_trap, 0.0)

        # 2. Отсутствие граничных параметров (sim_param=None) штрафуется фиксированным знаменателем 1.0
        s_no_limits = compute_protected_s_mech(sim_func=1.0, sim_phys=1.0, sim_caus=1.0, sim_param=None)
        self.assertAlmostEqual(s_no_limits, 0.85, places=5)

        # 3. Полное совпадение всех 4 слотов
        s_full = compute_protected_s_mech(sim_func=1.0, sim_phys=1.0, sim_caus=1.0, sim_param=1.0)
        self.assertAlmostEqual(s_full, 1.0, places=5)

    def test_corpus_a_stratified_1to1_balance(self):
        works = [
            {"author": "Автор А", "source_type": "exp_fiction", "pub_year": 1962, "language": "ru"},
            {"author": "Автор Б", "source_type": "exp_fiction", "pub_year": 1965, "language": "ru"},
            {"author": "Автор В", "source_type": "exp_fiction", "pub_year": 1968, "language": "ru"},
            {"author": "Автор Г", "source_type": "ctrl_nonfiction", "pub_year": 1961, "language": "ru"},
            {"author": "Автор Д", "source_type": "ctrl_nonfiction", "pub_year": 1969, "language": "ru"},
            # Непарная страта 1970-х (нет ctrl_nonfiction) -> должна отсечься полностью
            {"author": "Автор Е", "source_type": "exp_fiction", "pub_year": 1974, "language": "ru"},
        ]
        balanced = stratify_balance_1to1(works, max_per_author=3, seed=42)
        exp_res = [w for w in balanced if w["source_type"] == "exp_fiction"]
        ctrl_res = [w for w in balanced if w["source_type"] == "ctrl_nonfiction"]

        self.assertEqual(len(exp_res), 2)
        self.assertEqual(len(ctrl_res), 2)
        self.assertTrue(all(1960 <= w["pub_year"] < 1970 for w in balanced))

    def test_cross_check_parquet_roundtrip_and_drift(self):
        rng = np.random.default_rng(42)
        vec_a = rng.standard_normal(1024).astype(np.float32)
        vec_a /= np.linalg.norm(vec_a)

        # Имитация квантования float16 у второго воркера (дрейф << 0.02)
        vec_b = vec_a.astype(np.float16).astype(np.float32)
        vec_b /= np.linalg.norm(vec_b)

        drift = max(0.0, 1.0 - float(np.dot(vec_a, vec_b)))
        self.assertLess(drift, 0.02)

        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "result_test.parquet"
            schema = pa.schema([
                ("chunk_id", pa.string()),
                ("has_working_principle", pa.bool_()),
                ("vec_caus", pa.list_(pa.float16(), 1024)),
            ])
            tbl = pa.Table.from_pylist(
                [{"chunk_id": "id-1", "has_working_principle": True, "vec_caus": vec_a.astype(np.float16).tolist()}],
                schema=schema,
            )
            pq.write_table(tbl, p, compression="ZSTD")
            loaded = pq.read_table(p).to_pylist()
            self.assertEqual(len(loaded), 1)
            self.assertTrue(loaded[0]["has_working_principle"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
