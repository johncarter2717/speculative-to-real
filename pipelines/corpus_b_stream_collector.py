#!/usr/bin/env python3
"""
corpus_b_stream_collector.py — Потоковый сборщик и фильтр Корпуса Б (SPEC.md v1.4.1).

Позволяет формировать шарды `shard_XXXX.parquet` напрямую из открытых потоков
без скачивания многотерабайтных дампов на диск:
1. `openalex`: потоковое чтение партиций OpenAlex S3 snapshot по HTTP (.gz -> JSONL)
   с восстановлением текста из `abstract_inverted_index` и фильтрацией по матрице
   целевых доменов и междисциплинарных пересечений.
2. `arxiv`: потоковая фильтрация файла `arxiv-metadata-oai-snapshot.json` (.json или .zip)
   с фиксацией даты первой версии (`versions[0].created`).
3. `patentsview`: потоковая фильтрация TSV-таблиц USPTO PatentsView по дате подачи
   заявки (`filing_date`) и кодам классификации CPC/МПК.

Все записи на лету приводятся к стандарту `SPEC.md` v1.4.1 (`UUIDv5`, `char_start`,
`char_end`, `pub_date`, `external_id`, `meta_json`).
"""

import argparse
import csv
import gzip
import io
import json
import re
import unicodedata
import uuid
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import requests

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

# 1. Целевые домены для прямого включения (OpenAlex Topics / Subfields / Concepts)
CORE_DOMAINS_KEYWORDS: Set[str] = {
    "physics",
    "astronomy",
    "astrophysics",
    "cosmology",
    "quantum",
    "relativity",
    "plasma",
    "optics",
    "photonics",
    "aerospace",
    "astronautics",
    "robotics",
    "artificial intelligence",
    "computer vision",
    "neural networks",
    "cryptography",
    "telecommunications",
    "signal processing",
    "radar",
    "lidar",
    "materials science",
    "nanotechnology",
    "superconductivity",
    "metamaterials",
    "nuclear energy",
    "nuclear physics",
    "fusion",
    "energy storage",
    "fuel cells",
    "wireless power",
    "biomedical engineering",
    "neuroengineering",
    "brain-computer interface",
    "synthetic biology",
    "genetic engineering",
    "biophysics",
    "exobiology",
    "astrobiology",
    "geoengineering",
    "atmospheric science",
}

# 2. Прикладные домены, включаемые ТОЛЬКО при наличии междисциплинарного триггера
APPLIED_DOMAINS_KEYWORDS: Set[str] = {
    "civil engineering",
    "building",
    "architecture",
    "textile",
    "fibers",
    "automotive",
    "transportation",
    "agriculture",
    "food science",
    "ecology",
    "environmental engineering",
    "defense",
    "weapons",
    "ballistics",
}

INTERDISCIPLINARY_TRIGGERS: Set[str] = {
    "self-healing",
    "biomimetic",
    "mycelium",
    "additive manufacturing",
    "3d printing",
    "smart",
    "piezoelectric",
    "thermoelectric",
    "superhydrophobic",
    "metamaterial",
    "nanostructure",
    "levitation",
    "maglev",
    "vtol",
    "evtol",
    "autonomous",
    "hydroponics",
    "aeroponics",
    "cellular agriculture",
    "closed ecological",
    "life support",
    "carbon capture",
    "weather modification",
    "directed energy",
    "laser",
    "electromagnetic",
    "stealth",
    "camouflage",
    "space tether",
    "solar sail",
}

# 3. Целевые категории arXiv
ARXIV_ALLOWED_PREFIXES: Tuple[str, ...] = (
    "astro-ph",
    "gr-qc",
    "quant-ph",
    "physics.",
    "cond-mat.mtrl-sci",
    "cond-mat.supr-con",
    "cond-mat.mes-hall",
    "cs.AI",
    "cs.RO",
    "cs.CV",
    "cs.CL",
    "cs.CR",
    "cs.ET",
    "cs.SY",
    "eess.SP",
    "eess.SY",
    "q-bio.NC",
    "q-bio.BM",
    "q-bio.GN",
    "q-bio.TO",
)

# 4. Целевые префиксы патентной классификации CPC / МПК
PATENT_CPC_PREFIXES: Tuple[str, ...] = (
    "B64",      # Авиация, космонавтика, СВВП, БПЛА, солнечные паруса
    "B60L13",   # Магнитная левитация
    "B61B13",   # Вакуумные и нетрадиционные транспортные системы
    "G21B",     # Термоядерные реакторы
    "G21C",     # Ядерные реакторы
    "G21D",     # Ядерная энергетика
    "H01M",     # Химические источники тока и накопители энергии
    "H02J50",   # Беспроводная передача энергии
    "H04B",     # Системы связи (спутниковая, оптическая, квантовая)
    "H04L9",    # Криптография
    "G01S",     # Радиолокация, лидары, сонары, навигация
    "F41B6",    # Электромагнитные метательные установки (рельсотроны)
    "F41H13",   # Оружие направленной энергии (лазерное, пучковое, СВЧ)
    "F41H3",    # Камуфляж и стелс-технологии
    "F42B15",   # Управляемые ракеты и автономные носители
    "A61F2",    # Бионические протезы и импланты
    "A61N1",    # Нейростимуляция и нейроинтерфейсы
    "C12N15",   # Генная инженерия и синтетическая биология
    "A01G31",   # Гидропоника, аэропоника, замкнутые биосистемы
    "A01G15",   # Активное воздействие на погоду и атмосферу
    "B01D53",   # Прямое улавливание газов / геоинженерия
    "B82Y",     # Нанотехнологии и метаматериалы
    "G06N",     # Нейросети, квантовые и нейроморфные вычисления
)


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


def chunk_scientific_text(text: str, single_limit: int = 2500, min_chars: int = 800, max_chars: int = 1200) -> List[Tuple[int, int, str]]:
    norm = normalize_text(text)
    if not norm:
        return []
    if len(norm) <= single_limit:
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
        idx = end_idx if end_idx > idx else idx + 1
    return chunks


def reconstruct_openalex_abstract(inverted_index: Optional[Dict[str, List[int]]]) -> str:
    """Восстанавливает связный текст аннотации из abstract_inverted_index OpenAlex."""
    if not inverted_index or not isinstance(inverted_index, dict):
        return ""
    max_pos = -1
    for positions in inverted_index.values():
        if positions:
            local_max = max(positions)
            if local_max > max_pos:
                max_pos = local_max
    if max_pos < 0 or max_pos > 10000:
        return ""
    words = [""] * (max_pos + 1)
    for token, positions in inverted_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                words[pos] = token
    return " ".join(w for w in words if w).strip()


def is_relevant_domain(tags: Iterable[str], title_and_abstract: str) -> bool:
    """Проверяет попадание записи в матрицу доменов Корпуса Б."""
    tags_lower = " | ".join(t.lower() for t in tags if t)
    for core in CORE_DOMAINS_KEYWORDS:
        if core in tags_lower:
            return True

    has_applied = any(app in tags_lower for app in APPLIED_DOMAINS_KEYWORDS)
    if has_applied:
        text_lower = title_and_abstract.lower()
        if any(trig in text_lower or trig in tags_lower for trig in INTERDISCIPLINARY_TRIGGERS):
            return True
    return False


def parse_arxiv_v1_date(versions: List[Dict], fallback_created: str = "") -> str:
    """Извлекает дату первой версии препринта (v1) в формате YYYY-MM-DD."""
    raw_date = ""
    if versions and isinstance(versions, list):
        v1 = next((v for v in versions if v.get("version") == "v1"), versions[0])
        raw_date = v1.get("created", "")
    if not raw_date:
        raw_date = fallback_created
    for fmt in ("%a, %d %b %Y %H:%M:%S %Z", "%a, %d %b %Y %H:%M:%S %z", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(raw_date.strip(), fmt)
            return dt.strftime("%Y-%m-%d")
        except ValueError:
            continue
    year_match = re.search(r"(19\d{2}|20\d{2})", raw_date)
    return f"{year_match.group(1)}-01-01" if year_match else "1991-01-01"


def stream_arxiv_records(source_path: Path) -> Iterator[Dict]:
    """Потоково читает arxiv-metadata-oai-snapshot.json (или .zip/.gz) без загрузки в RAM."""
    if source_path.suffix == ".gz":
        stream = gzip.open(source_path, "rt", encoding="utf-8")
    elif source_path.suffix == ".zip":
        zf = zipfile.ZipFile(source_path, "r")
        json_name = next(name for name in zf.namelist() if name.endswith(".json"))
        stream = io.TextIOWrapper(zf.open(json_name, "r"), encoding="utf-8")
    else:
        stream = source_path.open("r", encoding="utf-8")

    with stream as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            cats = item.get("categories", "").split()
            if not any(cat.startswith(ARXIV_ALLOWED_PREFIXES) for cat in cats):
                continue

            title = (item.get("title") or "").strip()
            abstract = (item.get("abstract") or "").strip()
            if len(abstract) < 120:
                continue

            arxiv_id = str(item.get("id", "")).strip()
            doi = item.get("doi")
            pub_date = parse_arxiv_v1_date(item.get("versions", []), item.get("update_date", ""))
            authors = item.get("authors") or "Unknown"
            full_text = f"{title}.\n\n{abstract}"

            yield {
                "doc_id": f"arxiv:{arxiv_id}",
                "source_repo": "arxiv",
                "external_id": f"doi:{doi}" if doi else f"arxiv:{arxiv_id}",
                "source_type": "science",
                "author": authors[:500],
                "author_stem_bg": True,
                "title": title[:500],
                "pub_date": pub_date,
                "pub_year": int(pub_date[:4]),
                "text": full_text,
                "meta": {"categories": cats, "arxiv_id": arxiv_id, "version": "v1"},
            }


def stream_openalex_partition(url_or_path: str) -> Iterator[Dict]:
    """Потоково читает одну партицию OpenAlex (.gz по HTTP URL или локальному пути)."""
    if url_or_path.startswith(("http://", "https://")):
        resp = requests.get(url_or_path, stream=True, timeout=180)
        resp.raise_for_status()
        gz_stream = gzip.GzipFile(fileobj=resp.raw)
        text_stream = io.TextIOWrapper(gz_stream, encoding="utf-8")
    else:
        text_stream = gzip.open(url_or_path, "rt", encoding="utf-8")

    with text_stream as f:
        for line in f:
            if not line.strip():
                continue
            work = json.loads(line)
            if work.get("is_retracted"):
                continue

            abstract = reconstruct_openalex_abstract(work.get("abstract_inverted_index"))
            if len(abstract) < 120:
                continue

            title = (work.get("title") or "").strip()
            if not title:
                continue

            tags: List[str] = []
            primary_topic = work.get("primary_topic") or {}
            if primary_topic:
                tags.extend([
                    primary_topic.get("display_name", ""),
                    (primary_topic.get("subfield") or {}).get("display_name", ""),
                    (primary_topic.get("field") or {}).get("display_name", ""),
                ])
            for concept in work.get("concepts") or []:
                if (concept.get("score") or 0) >= 0.35:
                    tags.append(concept.get("display_name", ""))

            full_text = f"{title}.\n\n{abstract}"
            if not is_relevant_domain(tags, full_text):
                continue

            oa_id = (work.get("id") or "").replace("https://openalex.org/", "")
            doi = (work.get("doi") or "").replace("https://doi.org/", "")
            pub_date = work.get("publication_date") or f"{work.get('publication_year', 1900)}-01-01"
            if len(pub_date) == 4:
                pub_date = f"{pub_date}-01-01"

            authorships = work.get("authorships") or []
            author_names = [
                (a.get("author") or {}).get("display_name", "")
                for a in authorships[:5]
                if (a.get("author") or {}).get("display_name")
            ]
            author_str = ", ".join(author_names) if author_names else "Unknown"

            yield {
                "doc_id": f"openalex:{oa_id}",
                "source_repo": "openalex",
                "external_id": f"doi:{doi}" if doi else f"openalex:{oa_id}",
                "source_type": "science",
                "author": author_str[:500],
                "author_stem_bg": True,
                "title": title[:500],
                "pub_date": pub_date[:10],
                "pub_year": int(pub_date[:4]),
                "text": full_text,
                "meta": {
                    "openalex_id": oa_id,
                    "type": work.get("type"),
                    "cited_by_count": work.get("cited_by_count", 0),
                    "topics": list(dict.fromkeys(t for t in tags if t))[:8],
                },
            }


def stream_patentsview_jsonl(jsonl_path: Path) -> Iterator[Dict]:
    """
    Потоково читает предварительно объединённый поток патентов (JSONL с полями
    patent_id, filing_date, title, abstract, claim_1, cpc_codes, inventors).
    """
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            pat = json.loads(line)
            cpcs = [c.strip().upper() for c in pat.get("cpc_codes", [])]
            if not any(c.startswith(PATENT_CPC_PREFIXES) for c in cpcs):
                continue

            filing_date = (pat.get("filing_date") or "").strip()
            if len(filing_date) < 4:
                continue
            if len(filing_date) == 4:
                filing_date = f"{filing_date}-01-01"

            title = (pat.get("title") or "").strip()
            abstract = (pat.get("abstract") or "").strip()
            claim_1 = (pat.get("claim_1") or "").strip()
            combined = f"{title}.\n\nAbstract: {abstract}"
            if claim_1:
                combined += f"\n\nClaim 1: {claim_1}"

            if len(combined) < 120:
                continue

            pat_id = str(pat["patent_id"]).strip()
            yield {
                "doc_id": f"patentsview:{pat_id}",
                "source_repo": "patentsview",
                "external_id": pat_id,
                "source_type": "patent",
                "author": (pat.get("inventors") or "Unknown")[:500],
                "author_stem_bg": True,
                "title": title[:500],
                "pub_date": filing_date[:10],
                "pub_year": int(filing_date[:4]),
                "text": combined,
                "meta": {"cpc_codes": cpcs[:10], "date_type": "filing_date"},
            }


class ShardStreamWriter:
    """Буферизованный потоковый писатель шардов shard_XXXX.parquet (ZSTD)."""

    def __init__(self, output_dir: Path, prefix: str = "shard", rows_per_shard: int = 50000):
        self.output_dir = output_dir
        self.prefix = prefix
        self.rows_per_shard = rows_per_shard
        self.buffer: List[Dict] = []
        self.shard_idx = 0
        self.total_chunks = 0
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def add_document(self, doc: Dict) -> None:
        chunks = chunk_scientific_text(doc["text"])
        for char_start, char_end, chunk_text in chunks:
            self.buffer.append({
                "chunk_id": compute_chunk_id(doc["source_repo"], doc["doc_id"], char_start, char_end),
                "doc_id": doc["doc_id"],
                "source_repo": doc["source_repo"],
                "external_id": doc.get("external_id"),
                "source_type": doc["source_type"],
                "author": doc["author"],
                "author_stem_bg": doc.get("author_stem_bg"),
                "title": doc["title"],
                "pub_date": doc["pub_date"],
                "pub_year": int(doc["pub_year"]),
                "char_start": int(char_start),
                "char_end": int(char_end),
                "text": chunk_text,
                "meta_json": json.dumps(doc.get("meta", {}), ensure_ascii=False) if doc.get("meta") else None,
            })
            if len(self.buffer) >= self.rows_per_shard:
                self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        out_path = self.output_dir / f"{self.prefix}_{self.shard_idx:04d}.parquet"
        table = pa.Table.from_pylist(self.buffer, schema=SHARD_SCHEMA)
        pq.write_table(table, out_path, compression="ZSTD", compression_level=3)
        self.total_chunks += len(self.buffer)
        print(f"[FLUSH] {out_path} ({len(self.buffer)} chunks; total={self.total_chunks})")
        self.buffer.clear()
        self.shard_idx += 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Corpus B Streaming Collector (SPEC.md v1.4.1)")
    parser.add_argument("--source", choices=["arxiv", "openalex", "patentsview"], required=True)
    parser.add_argument("--input", type=str, required=True, help="Путь к локальному файлу или HTTP URL партиции OpenAlex")
    parser.add_argument("--output-dir", type=Path, default=Path("corpus_b_shards"))
    parser.add_argument("--prefix", type=str, default="shard_sci")
    parser.add_argument("--rows-per-shard", type=int, default=50000)
    parser.add_argument("--max-docs", type=int, default=0, help="Лимит документов для тестового прогона (0 = без лимита)")
    args = parser.parse_args()

    if args.source == "arxiv":
        doc_iter = stream_arxiv_records(Path(args.input))
    elif args.source == "openalex":
        doc_iter = stream_openalex_partition(args.input)
    else:
        doc_iter = stream_patentsview_jsonl(Path(args.input))

    writer = ShardStreamWriter(args.output_dir, prefix=args.prefix, rows_per_shard=args.rows_per_shard)
    processed = 0
    for doc in doc_iter:
        writer.add_document(doc)
        processed += 1
        if args.max_docs and processed >= args.max_docs:
            break

    writer.flush()
    print(f"[DONE] Source={args.source}: kept {processed} documents -> {writer.total_chunks} chunks (v{SCHEMA_VERSION})")


if __name__ == "__main__":
    main()
