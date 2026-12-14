"""
Инициализация мультивекторной коллекции Qdrant (v1.4) и пример вставки/поиска
с защитой от ловушки null (обязательное наличие working_principle и фиксированный знаменатель весов).

Зависимости:
pip install qdrant-client numpy
"""

from typing import Dict, Optional, List
import numpy as np
from qdrant_client import QdrantClient, models


COLLECTION_NAME = "speculative_concepts_v14"
VECTOR_DIM = 1024

WEIGHTS = {
    "vec_func": 0.15,   # purpose
    "vec_phys": 0.35,   # environment
    "vec_caus": 0.35,   # working_principle (обязательный)
    "vec_param": 0.15,  # limits (nullable)
}


def init_multivector_collection(client: QdrantClient, recreate: bool = False) -> None:
    if recreate and client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "vec_func": models.VectorParams(
                    size=VECTOR_DIM,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT16,
                ),
                "vec_phys": models.VectorParams(
                    size=VECTOR_DIM,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT16,
                ),
                "vec_caus": models.VectorParams(
                    size=VECTOR_DIM,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT16,
                ),
                "vec_param": models.VectorParams(
                    size=VECTOR_DIM,
                    distance=models.Distance.COSINE,
                    datatype=models.Datatype.FLOAT16,
                ),
            },
            # Оптимизация хранения на диске и в RAM
            hnsw_config=models.HnswConfigDiff(m=16, ef_construct=100),
        )

        # Индексы для быстрой хронологической фильтрации (T2 > T1 и T0 <= T1)
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="pub_year",
            field_schema=models.PayloadSchemaType.INTEGER,
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="source_type",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )
        client.create_payload_index(
            collection_name=COLLECTION_NAME,
            field_name="has_working_principle",
            field_schema=models.PayloadSchemaType.BOOL,
        )
        print(f"Коллекция '{COLLECTION_NAME}' успешно создана с 4 именованными векторами.")
    else:
        print(f"Коллекция '{COLLECTION_NAME}' уже существует.")


def upsert_concept(
    client: QdrantClient,
    point_id: str,
    vectors: Dict[str, Optional[List[float]]],
    payload: Dict,
) -> None:
    """
    Записывает точку в Qdrant только с непустыми (non-null) векторами.
    В payload фиксируется флаг has_working_principle для жёсткой фильтрации.
    """
    non_null_vectors = {
        k: v for k, v in vectors.items() if k in WEIGHTS and v is not None
    }
    payload["has_working_principle"] = "vec_caus" in non_null_vectors

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=non_null_vectors,
                payload=payload,
            )
        ],
    )


def search_future_matches(
    client: QdrantClient,
    query_vectors: Dict[str, Optional[List[float]]],
    fiction_year_t1: int,
    top_k: int = 20,
) -> List[Dict]:
    """
    Ищет научные/патентные соответствия (T2 > T1) по первичному якорю vec_caus
    и пересчитывает защищённый S_mech по всем 4 именованным векторам.
    """
    # Защита 1: если у фантастического концепта нет working_principle, поиск не выполняется
    if not query_vectors.get("vec_caus"):
        return []

    # Первичный отбор кандидатов по главному физическому механизму (vec_caus)
    hits = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vectors["vec_caus"],
        using="vec_caus",
        query_filter=models.Filter(
            must=[
                models.FieldCondition(
                    key="source_type",
                    match=models.MatchAny(any=["science", "patent"]),
                ),
                models.FieldCondition(
                    key="pub_year",
                    range=models.Range(gt=fiction_year_t1),
                ),
                models.FieldCondition(
                    key="has_working_principle",
                    match=models.MatchValue(value=True),
                ),
            ]
        ),
        with_vectors=True,
        with_payload=True,
        limit=top_k,
    ).points

    ranked_results = []
    for hit in hits:
        doc_vecs = hit.vector or {}
        s_mech = 0.0
        slot_sims = {}

        # Защита 2: фиксированный знаменатель sum(w_i) = 1.0
        for slot, weight in WEIGHTS.items():
            qv = query_vectors.get(slot)
            dv = doc_vecs.get(slot)
            if qv is not None and dv is not None:
                sim = float(max(0.0, np.dot(np.array(qv), np.array(dv))))
            else:
                sim = 0.0
            slot_sims[slot] = round(sim, 4)
            s_mech += weight * sim

        ranked_results.append({
            "science_id": hit.id,
            "pub_year": hit.payload.get("pub_year"),
            "title": hit.payload.get("title"),
            "s_mech": round(s_mech, 4),
            "slot_sims": slot_sims,
            "payload": hit.payload,
        })

    ranked_results.sort(key=lambda x: x["s_mech"], reverse=True)
    return ranked_results


if __name__ == "__main__":
    client = QdrantClient(url="http://localhost:6333")
    init_multivector_collection(client, recreate=False)
