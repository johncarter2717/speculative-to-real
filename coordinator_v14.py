#!/usr/bin/env python3
"""
coordinator_v14.py — Координатор индексации Qdrant, хронологического поиска (T2 > T1),
вторичного реранкинга (BAAI/bge-reranker-v2-m3) и аудита prior-art (T0 <= T1).
Соответствует SPEC.md v1.4.1 с полной трассируемостью источников (Provenance).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    Range,
    VectorParams,
)

COLLECTION_NAME = "speculative_concepts_v14"
WEIGHTS = {"func": 0.15, "phys": 0.35, "caus": 0.35, "param": 0.15}

MATCHES_SCHEMA = pa.schema([
    ("fiction_chunk_id", pa.string()),
    ("fiction_external_id", pa.string()),
    ("fiction_pub_date", pa.string()),
    ("fiction_coords", pa.string()),
    ("fiction_text", pa.string()),
    ("fiction_slots_json", pa.string()),
    ("science_chunk_id", pa.string()),
    ("science_repo", pa.string()),
    ("science_external_id", pa.string()),
    ("science_pub_date", pa.string()),
    ("science_coords", pa.string()),
    ("science_text", pa.string()),
    ("science_slots_json", pa.string()),
    ("sim_func", pa.float32()),
    ("sim_phys", pa.float32()),
    ("sim_caus", pa.float32()),
    ("sim_param", pa.float32()),
    ("fidelity_score", pa.float32()),
    ("reranker_score", pa.float32()),
    ("novelty_factor", pa.float32()),
    ("prior_art_external_id", pa.string()),
    ("foresight_index", pa.float32()),
])


def ensure_collection(client: QdrantClient) -> None:
    if client.collection_exists(COLLECTION_NAME):
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "vec_func": VectorParams(size=1024, distance=Distance.DOT),
            "vec_phys": VectorParams(size=1024, distance=Distance.DOT),
            "vec_caus": VectorParams(size=1024, distance=Distance.DOT),
            "vec_param": VectorParams(size=1024, distance=Distance.DOT),
        },
    )


def date_to_int(pub_date: str) -> int:
    """Преобразует YYYY-MM-DD в целое число YYYYMMDD для точной фильтрации в Qdrant."""
    clean = pub_date.replace("-", "")[:8]
    return int(clean.ljust(8, "0"))


def ingest_shard_pair(client: QdrantClient, shard_path: Path, result_path: Path) -> List[Dict]:
    shard_rows = {r["chunk_id"]: r for r in pq.read_table(shard_path).to_pylist()}
    result_rows = pq.read_table(result_path).to_pylist()

    points: List[PointStruct] = []
    merged_records: List[Dict] = []

    for res in result_rows:
        cid = res["chunk_id"]
        meta = shard_rows.get(cid, {})
        source_type = meta.get("source_type", "science")
        pub_date = res["pub_date"]
        pub_date_num = date_to_int(pub_date)

        vectors = {}
        for v_key in ("vec_func", "vec_phys", "vec_caus", "vec_param"):
            if res.get(v_key) is not None:
                vectors[v_key] = [float(x) for x in res[v_key]]

        payload = {
            "chunk_id": cid,
            "doc_id": res["doc_id"],
            "source_repo": res["source_repo"],
            "external_id": res.get("external_id"),
            "source_type": source_type,
            "pub_date": pub_date,
            "pub_date_num": pub_date_num,
            "pub_year": int(res["pub_year"]),
            "char_start": int(res["char_start"]),
            "char_end": int(res["char_end"]),
            "source_text": res["source_text"],
            "purpose": res.get("purpose"),
            "environment": res.get("environment"),
            "working_principle": res.get("working_principle"),
            "limits": res.get("limits"),
            "has_working_principle": bool(res["has_working_principle"]),
        }

        if vectors:
            points.append(PointStruct(id=cid, vector=vectors, payload=payload))
        merged_records.append({**payload, "vectors": vectors})

    if points:
        client.upsert(collection_name=COLLECTION_NAME, points=points)
    return merged_records


def dot_sim(v1: Optional[List[float]], v2: Optional[List[float]]) -> float:
    if v1 is None or v2 is None:
        return 0.0
    a = np.asarray(v1, dtype=np.float32)
    b = np.asarray(v2, dtype=np.float32)
    return float(np.dot(a, b))


def compute_protected_s_mech(fic_vecs: Dict, sci_vecs: Dict) -> Tuple[float, Dict[str, float]]:
    if "vec_caus" not in fic_vecs or "vec_caus" not in sci_vecs:
        return 0.0, {"func": 0.0, "phys": 0.0, "caus": 0.0, "param": 0.0}

    sims = {
        "func": dot_sim(fic_vecs.get("vec_func"), sci_vecs.get("vec_func")),
        "phys": dot_sim(fic_vecs.get("vec_phys"), sci_vecs.get("vec_phys")),
        "caus": dot_sim(fic_vecs.get("vec_caus"), sci_vecs.get("vec_caus")),
        "param": dot_sim(fic_vecs.get("vec_param"), sci_vecs.get("vec_param")),
    }
    s_mech = sum(WEIGHTS[k] * sims[k] for k in WEIGHTS)
    return float(s_mech), sims


def format_slots_text(rec: Dict) -> str:
    slots = {
        "purpose": rec.get("purpose"),
        "environment": rec.get("environment"),
        "working_principle": rec.get("working_principle"),
        "limits": rec.get("limits"),
    }
    return json.dumps(slots, ensure_ascii=False)


def rerank_pairs(query_text: str, candidate_texts: List[str], reranker_url: str) -> List[float]:
    if not candidate_texts:
        return []
    resp = requests.post(
        f"{reranker_url.rstrip('/')}/rerank",
        json={"query": query_text, "texts": candidate_texts},
        timeout=120,
    )
    resp.raise_for_status()
    scores = [0.0] * len(candidate_texts)
    for item in resp.json():
        scores[item["index"]] = float(item["score"])
    return scores


def check_prior_art(
    client: QdrantClient,
    fic_rec: Dict,
    tau_prior_high: float = 0.82,
    tau_prior_mid: float = 0.72,
) -> Tuple[float, Optional[str]]:
    """Обратный поиск (T0 <= T1) по научным статьям и патентам для оценки K_nov."""
    vec_caus = fic_rec["vectors"].get("vec_caus")
    if not vec_caus:
        return 0.0, None

    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=vec_caus,
        using="vec_caus",
        query_filter=Filter(
            must=[
                FieldCondition(key="source_type", match=MatchAny(any=["science", "patent"])),
                FieldCondition(key="has_working_principle", match=MatchValue(value=True)),
                FieldCondition(key="pub_date_num", range=Range(lte=fic_rec["pub_date_num"])),
            ]
        ),
        limit=3,
        with_payload=True,
        with_vectors=True,
    ).points

    if not hits:
        return 1.0, None

    best_s = 0.0
    best_ref = None
    for h in hits:
        s_val, _ = compute_protected_s_mech(fic_rec["vectors"], h.vector or {})
        if s_val > best_s:
            best_s = s_val
            best_ref = h.payload.get("external_id") or h.payload.get("doc_id")

    if best_s >= tau_prior_high:
        return 0.0, best_ref
    if best_s >= tau_prior_mid:
        return 0.5, best_ref
    return 1.0, None


def run_matching(
    client: QdrantClient,
    fiction_records: List[Dict],
    reranker_url: str,
    tau_caus: float = 0.68,
    top_k: int = 10,
) -> List[Dict]:
    matches: List[Dict] = []

    for fic in fiction_records:
        if fic["source_type"] not in ("exp_fiction", "ctrl_nonfiction"):
            continue
        if not fic["has_working_principle"] or "vec_caus" not in fic["vectors"]:
            continue

        candidates = client.query_points(
            collection_name=COLLECTION_NAME,
            query=fic["vectors"]["vec_caus"],
            using="vec_caus",
            query_filter=Filter(
                must=[
                    FieldCondition(key="source_type", match=MatchAny(any=["science", "patent"])),
                    FieldCondition(key="has_working_principle", match=MatchValue(value=True)),
                    FieldCondition(key="pub_date_num", range=Range(gt=fic["pub_date_num"])),
                ]
            ),
            score_threshold=tau_caus,
            limit=top_k,
            with_payload=True,
            with_vectors=True,
        ).points

        if not candidates:
            continue

        fic_slots_str = format_slots_text(fic)
        cand_slot_strs = [format_slots_text(c.payload) for c in candidates]
        rerank_scores = rerank_pairs(fic_slots_str, cand_slot_strs, reranker_url)

        k_nov, prior_ref = check_prior_art(client, fic)

        for cand, r_score in zip(candidates, rerank_scores):
            s_mech, sims = compute_protected_s_mech(fic["vectors"], cand.vector or {})
            sci = cand.payload
            matches.append({
                "fiction_chunk_id": fic["chunk_id"],
                "fiction_external_id": fic.get("external_id"),
                "fiction_pub_date": fic["pub_date"],
                "fiction_coords": f"{fic['doc_id']}:{fic['char_start']}-{fic['char_end']}",
                "fiction_text": fic["source_text"],
                "fiction_slots_json": fic_slots_str,
                "science_chunk_id": sci["chunk_id"],
                "science_repo": sci["source_repo"],
                "science_external_id": sci.get("external_id"),
                "science_pub_date": sci["pub_date"],
                "science_coords": f"{sci['doc_id']}:{sci['char_start']}-{sci['char_end']}",
                "science_text": sci["source_text"],
                "science_slots_json": format_slots_text(sci),
                "sim_func": sims["func"],
                "sim_phys": sims["phys"],
                "sim_caus": sims["caus"],
                "sim_param": sims["param"],
                "fidelity_score": s_mech,
                "reranker_score": r_score,
                "novelty_factor": k_nov,
                "prior_art_external_id": prior_ref,
                "foresight_index": float(s_mech * k_nov),
            })

    return matches


def main() -> None:
    parser = argparse.ArgumentParser(description="Coordinator Matching & Audit Pipeline (SPEC.md v1.4.1)")
    parser.add_argument("--shards-dir", type=Path, required=True, help="Директория с парыми shard_*.parquet и result_*.parquet")
    parser.add_argument("--output", type=Path, default=Path("matches_validated.parquet"))
    parser.add_argument("--qdrant-url", type=str, default="http://localhost:6333")
    parser.add_argument("--reranker-url", type=str, default="http://localhost:8082")
    parser.add_argument("--tau-caus", type=float, default=0.68)
    args = parser.parse_args()

    client = QdrantClient(url=args.qdrant_url)
    ensure_collection(client)

    all_records: List[Dict] = []
    for res_file in sorted(args.shards_dir.glob("result_*.parquet")):
        shard_name = res_file.name.replace("result_", "shard_")
        shard_file = args.shards_dir / shard_name
        if shard_file.exists():
            all_records.extend(ingest_shard_pair(client, shard_file, res_file))

    matches = run_matching(client, all_records, args.reranker_url, tau_caus=args.tau_caus)
    out_table = pa.Table.from_pylist(matches, schema=MATCHES_SCHEMA)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, args.output, compression="ZSTD", compression_level=3)
    print(f"[OK] Saved {len(matches)} validated matches to {args.output}")


if __name__ == "__main__":
    main()
