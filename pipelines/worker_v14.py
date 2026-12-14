#!/usr/bin/env python3
"""
worker_v14.py — Эталонный клиент-воркер мультивекторной экстракции (SPEC.md v1.4.1).
Читает shard_XXXX.parquet, извлекает 4 слота по адаптированной ТРИЗ-онтологии,
векторизует непустые слоты через BAAI/bge-m3 и сохраняет result_XXXX.parquet
со встроенным исходным текстом и координатами воспроизводимости (Provenance).
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests

WORKER_VERSION = "1.4.1"

SYSTEM_PROMPT = """You are a rigorous scientific and engineering information extraction engine. Your task is to extract verifiable physical, astrophysical, biological, or technological concepts from a text chunk into a strict JSON object with exactly 4 keys: "purpose", "environment", "working_principle", "limits".

CRITICAL RULES (STRICT NULL POLICY):
1. Do NOT hallucinate, extrapolate, or infer scientific mechanisms that are not explicitly stated in the text.
2. If a slot is not described in the text, set its value to null.
3. If the text describes only a wish, magical effect, or abstract goal without explaining HOW it works physically/biologically/computationally, set "working_principle" to null.
4. Keep descriptions concise, objective, and written in neutral technical English (translate from Russian if the input is in Russian).

SLOT DEFINITIONS (ADAPTED TRIZ ONTOLOGY):
- "purpose": The observable phenomenon, practical function, or end effect.
- "environment": The physical fields, matter states, biological substrates, or computational media involved.
- "working_principle": Causal chain [Input Action] -> [Physical/Chemical/Biological Effect] -> [Output Result]. Set to null if missing.
- "limits": Spatial/temporal scales, energy/temperature/pressure thresholds, resource limits, or side effects. Set to null if missing.

Output ONLY valid JSON matching the schema."""

RESULT_SCHEMA = pa.schema([
    ("chunk_id", pa.string()),
    ("doc_id", pa.string()),
    ("source_repo", pa.string()),
    ("external_id", pa.string()),
    ("pub_date", pa.string()),
    ("pub_year", pa.int16()),
    ("char_start", pa.int32()),
    ("char_end", pa.int32()),
    ("source_text", pa.string()),
    ("purpose", pa.string()),
    ("environment", pa.string()),
    ("working_principle", pa.string()),
    ("limits", pa.string()),
    ("has_working_principle", pa.bool_()),
    ("vec_func", pa.list_(pa.float16(), 1024)),
    ("vec_phys", pa.list_(pa.float16(), 1024)),
    ("vec_caus", pa.list_(pa.float16(), 1024)),
    ("vec_param", pa.list_(pa.float16(), 1024)),
    ("worker_version", pa.string()),
])


def extract_slots_llm(
    text: str,
    llm_url: str,
    model_name: str,
    grammar_text: Optional[str] = None,
) -> Dict[str, Optional[str]]:
    payload = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Text chunk:\n{text}"},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 512,
    }
    if grammar_text:
        payload["grammar"] = grammar_text
    else:
        payload["response_format"] = {"type": "json_object"}

    resp = requests.post(f"{llm_url.rstrip('/')}/chat/completions", json=payload, timeout=120)
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    parsed = json.loads(content)

    clean: Dict[str, Optional[str]] = {}
    for key in ("purpose", "environment", "working_principle", "limits"):
        val = parsed.get(key)
        if isinstance(val, str) and val.strip() and val.strip().lower() != "null":
            clean[key] = val.strip()
        else:
            clean[key] = None
    return clean


def embed_batch_tei(texts: List[str], tei_url: str) -> List[List[float]]:
    if not texts:
        return []
    resp = requests.post(
        f"{tei_url.rstrip('/')}/embed",
        json={"inputs": texts, "normalize": True},
        timeout=120,
    )
    resp.raise_for_status()
    raw_vecs = np.asarray(resp.json(), dtype=np.float32)
    norms = np.linalg.norm(raw_vecs, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    normed_f16 = (raw_vecs / norms).astype(np.float16)
    return normed_f16.tolist()


def process_shard(
    shard_path: Path,
    output_path: Path,
    llm_url: str,
    llm_model: str,
    tei_url: str,
    grammar_path: Optional[Path] = None,
    batch_size: int = 32,
) -> None:
    grammar_text = grammar_path.read_text(encoding="utf-8") if grammar_path and grammar_path.exists() else None
    table = pq.read_table(shard_path)
    records = table.to_pylist()

    extracted_list: List[Dict[str, Optional[str]]] = []
    texts_to_embed: List[str] = []
    slot_pointers: List[tuple] = []

    for idx, rec in enumerate(records):
        slots = extract_slots_llm(rec["text"], llm_url, llm_model, grammar_text)
        extracted_list.append(slots)
        for slot_key in ("purpose", "environment", "working_principle", "limits"):
            if slots[slot_key] is not None:
                slot_pointers.append((idx, slot_key))
                texts_to_embed.append(slots[slot_key])

    vectors_by_idx: List[Dict[str, Optional[List[float]]]] = [
        {"purpose": None, "environment": None, "working_principle": None, "limits": None}
        for _ in records
    ]

    for start in range(0, len(texts_to_embed), batch_size):
        batch_texts = texts_to_embed[start : start + batch_size]
        batch_vecs = embed_batch_tei(batch_texts, tei_url)
        for (rec_idx, slot_key), vec in zip(slot_pointers[start : start + batch_size], batch_vecs):
            vectors_by_idx[rec_idx][slot_key] = vec

    out_rows: List[Dict] = []
    for rec, slots, vecs in zip(records, extracted_list, vectors_by_idx):
        has_wp = slots["working_principle"] is not None
        out_rows.append({
            "chunk_id": rec["chunk_id"],
            "doc_id": rec["doc_id"],
            "source_repo": rec["source_repo"],
            "external_id": rec.get("external_id"),
            "pub_date": rec["pub_date"],
            "pub_year": rec["pub_year"],
            "char_start": rec["char_start"],
            "char_end": rec["char_end"],
            "source_text": rec["text"],
            "purpose": slots["purpose"],
            "environment": slots["environment"],
            "working_principle": slots["working_principle"],
            "limits": slots["limits"],
            "has_working_principle": has_wp,
            "vec_func": vecs["purpose"],
            "vec_phys": vecs["environment"],
            "vec_caus": vecs["working_principle"],
            "vec_param": vecs["limits"],
            "worker_version": WORKER_VERSION,
        })

    out_table = pa.Table.from_pylist(out_rows, schema=RESULT_SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(out_table, output_path, compression="ZSTD", compression_level=3)
    print(f"[OK] Worker v{WORKER_VERSION} saved {len(out_rows)} records to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed Worker Client (SPEC.md v1.4.1)")
    parser.add_argument("--shard", type=Path, required=True, help="Входной shard_XXXX.parquet")
    parser.add_argument("--output", type=Path, required=True, help="Выходной result_XXXX.parquet")
    parser.add_argument("--llm-url", type=str, default="http://localhost:8080/v1")
    parser.add_argument("--llm-model", type=str, default="qwen2.5-7b-instruct")
    parser.add_argument("--tei-url", type=str, default="http://localhost:8081")
    parser.add_argument("--grammar", type=Path, default=Path("extraction_v14.gbnf"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    process_shard(
        shard_path=args.shard,
        output_path=args.output,
        llm_url=args.llm_url,
        llm_model=args.llm_model,
        tei_url=args.tei_url,
        grammar_path=args.grammar,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
