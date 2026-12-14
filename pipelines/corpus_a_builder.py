#!/usr/bin/env python3
"""
corpus_a_builder.py — Сборщик, верификатор метаданных (Wikidata/ISFDB) и
стратифицированный балансировщик Корпуса А (exp_fiction vs ctrl_nonfiction).

Формирует шарды `shard_corpA_XXXX.parquet` по стандарту SPEC.md v1.4.1:
1. Сверка даты первой публикации (защита от сдвига дат на переизданиях).
2. Автоматическое определение `author_stem_bg` через Wikidata SPARQL API
   с локальным дисковым кэшем (JSON) во избежание повторных запросов.
3. Стратифицированная балансировка 1:1 по парам (десятилетие, язык) с лимитом
   на число книг одного автора и детерминированным seed=42.
4. Нарезка текстов с точными символьными смещениями (char_start, char_end)
   и генерация UUIDv5.
"""

import argparse
import json
import random
import re
import time
import unicodedata
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import requests

SCHEMA_VERSION = "1.4.1"
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"
USER_AGENT = "SpeculativeToRealResearchBot/1.4.1 (mailto:research@example.org)"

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

STEM_KEYWORDS: Set[str] = {
    "physics", "physicist", "astrophysics", "astrophysicist", "astronomy", "astronomer",
    "engineering", "engineer", "aerospace", "mechanical", "electrical", "chemical",
    "mathematics", "mathematician", "computer science", "computer scientist", "programmer",
    "chemistry", "chemist", "biology", "biologist", "biochemistry", "genetics",
    "medicine", "physician", "surgeon", "neuroscience", "geology", "geologist",
    "физик", "физика", "астроном", "астрономия", "инженер", "инженерия",
    "математик", "математика", "программист", "информатика", "химик", "химия",
    "биолог", "биология", "врач", "медицина", "геолог", "кибернетик",
}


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


def chunk_fiction_text(text: str, min_chars: int = 800, max_chars: int = 1200) -> List[Tuple[int, int, str]]:
    norm = normalize_text(text)
    if not norm:
        return []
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


class WikidataEnricher:
    """Кэширующий клиент Wikidata SPARQL для проверки первых дат публикаций и STEM-образования."""

    def __init__(self, cache_path: Path, offline: bool = False):
        self.cache_path = cache_path
        self.offline = offline
        self.cache: Dict[str, Dict] = {"authors": {}, "works": {}}
        if cache_path.exists():
            self.cache = json.loads(cache_path.read_text(encoding="utf-8"))

    def save_cache(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, ensure_ascii=False, indent=2), encoding="utf-8")

    def _run_sparql(self, query: str) -> List[Dict]:
        if self.offline:
            return []
        headers = {"Accept": "application/sparql-results+json", "User-Agent": USER_AGENT}
        try:
            resp = requests.get(WIKIDATA_SPARQL_URL, params={"query": query}, headers=headers, timeout=30)
            resp.raise_for_status()
            time.sleep(0.35)
            return resp.json().get("results", {}).get("bindings", [])
        except Exception as exc:
            print(f"[WARN] Wikidata SPARQL fallback ({exc})")
            return []

    def check_author_stem(self, author_name: str, explicit_flag: Optional[bool] = None) -> Optional[bool]:
        if explicit_flag is not None:
            return bool(explicit_flag)
        key = author_name.strip().lower()
        if key in self.cache["authors"]:
            return self.cache["authors"][key].get("stem_bg")

        escaped = author_name.replace('"', '\\"')
        query = f"""
        SELECT ?itemLabel ?occLabel ?eduLabel ?fieldLabel WHERE {{
          ?item wdt:P31 wd:Q5 .
          ?item rdfs:label ?label .
          FILTER(LCASE(STR(?label)) = LCASE("{escaped}"))
          OPTIONAL {{ ?item wdt:P106 ?occ . }}
          OPTIONAL {{ ?item wdt:P69 ?edu . }}
          OPTIONAL {{ ?item wdt:P101 ?field . }}
          SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en,ru". }}
        }} LIMIT 30
        """
        rows = self._run_sparql(query)
        if not rows:
            self.cache["authors"][key] = {"stem_bg": None, "evidence": []}
            return None

        evidence: List[str] = []
        for r in rows:
            for col in ("occLabel", "eduLabel", "fieldLabel"):
                val = r.get(col, {}).get("value", "")
                if val:
                    evidence.append(val)

        if not evidence:
            self.cache["authors"][key] = {"stem_bg": None, "evidence": []}
            return None

        joined = " | ".join(evidence).lower()
        is_stem = any(kw in joined for kw in STEM_KEYWORDS)
        self.cache["authors"][key] = {"stem_bg": is_stem, "evidence": list(dict.fromkeys(evidence))[:10]}
        return is_stem

    def verify_earliest_pub_date(self, title: str, author_name: str, local_date: str) -> str:
        """Возвращает наиболее раннюю подтверждённую дату публикации (защита от репринтов)."""
        key = f"{author_name.strip().lower()}::{title.strip().lower()}"
        if key in self.cache["works"]:
            wd_date = self.cache["works"][key].get("earliest_date")
            return wd_date if wd_date and wd_date < local_date else local_date

        escaped_title = title.replace('"', '\\"')
        query = f"""
        SELECT (MIN(?pubDate) AS ?minDate) WHERE {{
          ?work wdt:P577 ?pubDate .
          ?work rdfs:label ?wLabel .
          FILTER(LCASE(STR(?wLabel)) = LCASE("{escaped_title}"))
        }}
        """
        rows = self._run_sparql(query)
        wd_date = None
        if rows and "minDate" in rows[0]:
            raw_val = rows[0]["minDate"]["value"]
            if len(raw_val) >= 10:
                wd_date = raw_val[:10]

        self.cache["works"][key] = {"earliest_date": wd_date, "local_date": local_date}
        if wd_date and wd_date < local_date:
            return wd_date
        return local_date


def stratify_and_balance(
    works: List[Dict],
    max_per_author_per_stratum: int = 3,
    seed: int = 42,
) -> Tuple[List[Dict], Dict]:
    """
    Выполняет стратифицированную балансировку 1:1 между exp_fiction и ctrl_nonfiction
    по ключам (decade, language).
    """
    rng = random.Random(seed)
    strata: Dict[Tuple[int, str], Dict[str, List[Dict]]] = defaultdict(lambda: {"exp_fiction": [], "ctrl_nonfiction": []})

    for w in works:
        stype = w["source_type"]
        if stype not in ("exp_fiction", "ctrl_nonfiction"):
            continue
        decade = (int(w["pub_year"]) // 10) * 10
        lang = (w.get("language") or "en").lower()[:2]
        strata[(decade, lang)][stype].append(w)

    selected: List[Dict] = []
    report = {"seed": seed, "strata": {}}

    for (decade, lang), groups in sorted(strata.items()):
        exp_list = list(groups["exp_fiction"])
        ctrl_list = list(groups["ctrl_nonfiction"])
        rng.shuffle(exp_list)
        rng.shuffle(ctrl_list)

        def cap_by_author(items: List[Dict]) -> List[Dict]:
            counts: Dict[str, int] = defaultdict(int)
            out: List[Dict] = []
            for item in items:
                auth = item["author"].strip().lower()
                if counts[auth] < max_per_author_per_stratum:
                    counts[auth] += 1
                    out.append(item)
            return out

        exp_capped = cap_by_author(exp_list)
        ctrl_capped = cap_by_author(ctrl_list)
        n_pair = min(len(exp_capped), len(ctrl_capped))

        chosen_exp = exp_capped[:n_pair]
        chosen_ctrl = ctrl_capped[:n_pair]
        selected.extend(chosen_exp)
        selected.extend(chosen_ctrl)

        report["strata"][f"{decade}s_{lang}"] = {
            "available_exp": len(exp_list),
            "available_ctrl": len(ctrl_list),
            "selected_per_group": n_pair,
        }

    return selected, report


def build_corpus_a_shards(
    works: List[Dict],
    output_dir: Path,
    enricher: WikidataEnricher,
    rows_per_shard: int = 25000,
    seed: int = 42,
) -> None:
    enriched_works: List[Dict] = []
    for w in works:
        text_content = w.get("text")
        if not text_content and w.get("text_path"):
            text_content = Path(w["text_path"]).read_text(encoding="utf-8")
        if not text_content or len(text_content.strip()) < 200:
            continue

        verified_date = enricher.verify_earliest_pub_date(w["title"], w["author"], w["pub_date"])
        stem_bg = enricher.check_author_stem(w["author"], w.get("author_stem_bg"))

        enriched_works.append({
            **w,
            "text": text_content,
            "pub_date": verified_date,
            "pub_year": int(verified_date[:4]),
            "author_stem_bg": stem_bg,
        })

    enricher.save_cache()
    balanced_works, balance_report = stratify_and_balance(enriched_works, seed=seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "corpus_a_balance_report.json"
    report_path.write_text(json.dumps(balance_report, ensure_ascii=False, indent=2), encoding="utf-8")

    buffer: List[Dict] = []
    shard_idx = 0
    total_chunks = 0

    for w in balanced_works:
        source_repo = w.get("source_repo", "local_corpus_a")
        doc_id = w["doc_id"]
        chunks = chunk_fiction_text(w["text"])
        meta = {
            "language": w.get("language", "en"),
            "genre_group": w["source_type"],
            "original_input_date": w["pub_date"],
            "isfdb_id": w.get("isfdb_id"),
        }
        for char_start, char_end, chunk_text in chunks:
            buffer.append({
                "chunk_id": compute_chunk_id(source_repo, doc_id, char_start, char_end),
                "doc_id": doc_id,
                "source_repo": source_repo,
                "external_id": w.get("external_id"),
                "source_type": w["source_type"],
                "author": w["author"],
                "author_stem_bg": w["author_stem_bg"],
                "title": w["title"],
                "pub_date": w["pub_date"],
                "pub_year": int(w["pub_year"]),
                "char_start": int(char_start),
                "char_end": int(char_end),
                "text": chunk_text,
                "meta_json": json.dumps(meta, ensure_ascii=False),
            })
            if len(buffer) >= rows_per_shard:
                out_file = output_dir / f"shard_corpA_{shard_idx:04d}.parquet"
                pq.write_table(pa.Table.from_pylist(buffer, schema=SHARD_SCHEMA), out_file, compression="ZSTD", compression_level=3)
                total_chunks += len(buffer)
                buffer.clear()
                shard_idx += 1

    if buffer:
        out_file = output_dir / f"shard_corpA_{shard_idx:04d}.parquet"
        pq.write_table(pa.Table.from_pylist(buffer, schema=SHARD_SCHEMA), out_file, compression="ZSTD", compression_level=3)
        total_chunks += len(buffer)

    print(f"[OK] Corpus A balanced: {len(balanced_works)} works -> {total_chunks} chunks in {output_dir}")
    print(f"[OK] Balance report saved to {report_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Corpus A Stratified Builder & Wikidata Enricher (v1.4.1)")
    parser.add_argument("--manifest", type=Path, required=True, help="JSONL-манифест произведений (exp_fiction и ctrl_nonfiction)")
    parser.add_argument("--output-dir", type=Path, default=Path("corpus_a_shards"))
    parser.add_argument("--cache", type=Path, default=Path(".cache/wikidata_cache.json"))
    parser.add_argument("--offline", action="store_true", help="Не выполнять сетевые запросы к Wikidata SPARQL")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    works: List[Dict] = []
    with args.manifest.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                works.append(json.loads(line))

    enricher = WikidataEnricher(cache_path=args.cache, offline=args.offline)
    build_corpus_a_shards(works, args.output_dir, enricher, seed=args.seed)


if __name__ == "__main__":
    main()
