#!/usr/bin/env python3
"""
reference_parser.py — Эталонный парсер и генератор шардов Apache Parquet (SPEC.md v1.4.1).
Обеспечивает детерминированную нарезку текстов с сохранением символьных смещений
(char_start, char_end), внешних идентификаторов (external_id) и точных дат (pub_date).
"""

import argparse
import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq

SCHEMA_VERSION = "1.4.1"

SHARD_SCHEMA = pa.schema([
    ("chunk_id", pa.string()),
    ("doc_id", pa.string()),
    ("source_repo", pa.string()),
    ("external_id", pa.string()),
    ("source_type", pa.string()),
    ("author", pa.string()),
    ("author_stem_bg", pa.bool_()),
    ("title", pa.string()),
    ("pub_date", pa.string()),
    ("pub_year", pa.int16()),
    ("char_start", pa.int32()),
    ("char_end", pa.int32()),
    ("text", pa.string()),
    ("meta_json", pa.string()),
])


def normalize_text(raw: str) -> str:
    text = unicodedata.normalize("NFC", raw)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def compute_chunk_id(source_repo: str, doc_id: str, char_start: int, char_end: int) -> str:
    key = f"{source_repo}:{doc_id}:{char_start}:{char_end}"
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def split_sentences_with_offsets(text: str) -> List[Tuple[int, int, str]]:
    """Разбивает нормализованный текст на предложения с точными символьными смещениями."""
    spans: List[Tuple[int, int, str]] = []
    pattern = re.compile(r"[^.!?\n]+(?:[.!?]+|$)", re.MULTILINE)
    for match in pattern.finditer(text):
        raw_seg = match.group(0)
        stripped = raw_seg.strip()
        if not stripped:
            continue
        lead_ws = len(raw_seg) - len(raw_seg.lstrip())
        trail_ws = len(raw_seg) - len(raw_seg.rstrip())
        start = match.start() + lead_ws
        end = match.end() - trail_ws
        spans.append((start, end, text[start:end]))
    return spans


def chunk_document(
    text: str,
    min_chars: int = 800,
    max_chars: int = 1200,
    single_chunk_limit: int = 2500,
    is_abstract_or_patent: bool = False,
) -> List[Tuple[int, int, str]]:
    """Формирует фрагменты с перекрытием в 1 предложение и точными координатами."""
    norm = normalize_text(text)
    if not norm:
        return []
    if is_abstract_or_patent and len(norm) <= single_chunk_limit:
        return [(0, len(norm), norm)]

    sentences = split_sentences_with_offsets(norm)
    if not sentences:
        return [(0, len(norm), norm)]

    chunks: List[Tuple[int, int, str]] = []
    idx = 0
    n = len(sentences)

    while idx < n:
        start_char = sentences[idx][0]
        end_idx = idx
        while end_idx < n:
            cand_end = sentences[end_idx][1]
            length = cand_end - start_char
            if length >= min_chars and (end_idx + 1 == n or (sentences[end_idx + 1][1] - start_char) > max_chars):
                break
            if length >= max_chars:
                break
            end_idx += 1
        if end_idx >= n:
            end_idx = n - 1

        end_char = sentences[end_idx][1]
        chunks.append((start_char, end_char, norm[start_char:end_char]))

        if end_idx >= n - 1:
            break
        # Перекрытие в 1 последнее предложение (если в чанке > 1 предложения)
        idx = end_idx if end_idx > idx else idx + 1

    return chunks


def build_shard_records(documents: List[Dict]) -> List[Dict]:
    rows: List[Dict] = []
    for doc in documents:
        source_repo = doc["source_repo"]
        doc_id = doc["doc_id"]
        source_type = doc["source_type"]
        is_sci = source_type in ("science", "patent")
        pub_date = doc["pub_date"]
        pub_year = int(doc.get("pub_year") or int(pub_date[:4]))

        chunks = chunk_document(doc["text"], is_abstract_or_patent=is_sci)
        for char_start, char_end, chunk_text in chunks:
            rows.append({
                "chunk_id": compute_chunk_id(source_repo, doc_id, char_start, char_end),
                "doc_id": doc_id,
                "source_repo": source_repo,
                "external_id": doc.get("external_id"),
                "source_type": source_type,
                "author": doc["author"],
                "author_stem_bg": doc.get("author_stem_bg"),
                "title": doc["title"],
                "pub_date": pub_date,
                "pub_year": pub_year,
                "char_start": char_start,
                "char_end": char_end,
                "text": chunk_text,
                "meta_json": json.dumps(doc.get("meta", {}), ensure_ascii=False) if doc.get("meta") else None,
            })
    return rows


def write_shard(rows: List[Dict], output_path: Path) -> None:
    table = pa.Table.from_pylist(rows, schema=SHARD_SCHEMA)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, output_path, compression="ZSTD", compression_level=3)


def generate_demo_shard(output_path: Path) -> None:
    demo_docs = [
        {
            "doc_id": "clarke_1945_wireless_world",
            "source_repo": "archive_org",
            "external_id": "issn:0043-0641/1945-10",
            "source_type": "exp_fiction",
            "author": "Arthur C. Clarke",
            "author_stem_bg": True,
            "title": "Extra-Terrestrial Relays",
            "pub_date": "1945-10-01",
            "text": (
                "A rocket station placed at an orbital radius of 42,000 kilometers above the Earth's center "
                "revolves in the equatorial plane with a period of exactly 24 hours, remaining fixed over a "
                "single geographic longitude. Three such geostationary relay stations separated by 120 degrees "
                "can provide continuous microwave television and radio coverage across the entire inhabited globe."
            ),
            "meta": {"domain": "telecommunications", "language": "en"},
        },
        {
            "doc_id": "pierce_1955_jet_propulsion",
            "source_repo": "openalex",
            "external_id": "doi:10.2514/8.6648",
            "source_type": "science",
            "author": "John R. Pierce",
            "author_stem_bg": True,
            "title": "Orbital Radio Relays",
            "pub_date": "1955-04-01",
            "text": (
                "Passive and active microwave repeaters placed in 24-hour geosynchronous equatorial orbits at "
                "approximately 35,800 km altitude enable high-bandwidth transoceanic radio communication links "
                "with stationary ground-based parabolic antennas."
            ),
            "meta": {"journal": "Jet Propulsion", "cpc_or_topics": ["Satellite communications"]},
        },
    ]
    rows = build_shard_records(demo_docs)
    write_shard(rows, output_path)
    print(f"[OK] Demo shard written to {output_path} ({len(rows)} chunks, schema v{SCHEMA_VERSION})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reference Parquet Shard Parser (SPEC.md v1.4.1)")
    parser.add_argument("--input", type=Path, help="Входной JSONL с документами")
    parser.add_argument("--output", type=Path, default=Path("shard_0000.parquet"), help="Выходной .parquet файл")
    parser.add_argument("--demo", action="store_true", help="Сгенерировать демонстрационный шард")
    args = parser.parse_args()

    if args.demo:
        generate_demo_shard(args.output)
        return

    if not args.input or not args.input.exists():
        raise FileNotFoundError("Укажите существующий файл --input (JSONL) или используйте --demo")

    docs = []
    with args.input.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                docs.append(json.loads(line))

    rows = build_shard_records(docs)
    write_shard(rows, args.output)
    print(f"[OK] Processed {len(docs)} docs -> {len(rows)} chunks in {args.output}")


if __name__ == "__main__":
    main()
