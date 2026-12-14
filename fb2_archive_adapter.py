#!/usr/bin/env python3
"""
fb2_archive_adapter.py — Потоковый адаптер-парсер .fb2 и .fb2.zip архивов
для подготовки манифеста Корпуса А (совместим с corpus_a_builder.py, v1.4.1).

Функциональность:
1. Читает отдельные файлы `.fb2` или целые архивы `.zip` с тысячами книг без
   распаковки на диск.
2. Извлекает метаданные из `<description>/<title-info>`:
   - автор (ФИО), название, язык оригинала/книги (`<lang>`, `<src-lang>`),
   - жанры (`<genre>`), год (`<date value="...">` или `<year>`).
3. Применяет встроенные фильтры чистоты для научной пробы:
   - оставляет только оригинальные русскоязычные тексты (`lang == "ru"` и отсутствие
     иностранного `<src-lang>`), чтобы исключить двойной перевод;
   - разделяет произведения на `exp_fiction` (только твёрдая/научная НФ: `sf`, `sf_hard`,
     `sf_space`, `sf_cyberpunk`, `sf_social`, `sf_etc` без фэнтези/ЛитРПГ) и
     `ctrl_nonfiction` (`prose_classic`, `prose_contemporary`, `prose_rus_classic`, `prose_history`);
   - отсекает книги без подтверждённого года или новее заданного порога (по умолчанию 2000 г.).
4. Извлекает чистый текст исключительно из основного `<body/>` (игнорируя `<body name="notes">`
   и бинарные вложения `<binary>`), удаляет HTML/XML-теги и дедуплицирует по `(автор, название)`.
5. Записывает готовый JSONL-манифест для прямой передачи в `corpus_a_builder.py`.
"""

import argparse
import hashlib
import json
import re
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Set, Tuple

# Жанры FB2 для экспериментальной группы (научная фантастика без фэнтези и ЛитРПГ)
EXP_FICTION_GENRES: Set[str] = {
    "sf",
    "sf_hard",
    "sf_space",
    "sf_cyberpunk",
    "sf_social",
    "sf_techno",
    "sf_postapocalyptic",
    "sf_etc",
}

# Исключаемые поджанры, даже если у книги стоит общий тег `sf`
EXCLUDED_FANTASY_TAGS: Set[str] = {
    "sf_fantasy",
    "sf_heroic",
    "sf_epic",
    "sf_urban",
    "sf_magic",
    "sf_mystic",
    "sf_horror",
    "sf_humor",
    "sf_litrpg",
    "popadancy",
    "love_sf",
}

# Жанры FB2 для контрольной группы (реалистическая и историческая проза)
CTRL_NONFICTION_GENRES: Set[str] = {
    "prose",
    "prose_classic",
    "prose_rus_classic",
    "prose_contemporary",
    "prose_history",
    "prose_military",
    "adventure",
    "adv_history",
    "adv_maritime",
    "adv_geo",
}


def strip_ns(tag: str) -> str:
    return tag.split("}", 1)[-1] if "}" in tag else tag


def clean_whitespace(text: str) -> str:
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_key(text: str) -> str:
    cleaned = re.sub(r"[^a-zа-яё0-9]+", " ", text.lower()).strip()
    return re.sub(r"\s+", " ", cleaned)


def extract_year(raw_date: str) -> Optional[int]:
    if not raw_date:
        return None
    m = re.search(r"(18\d{2}|19\d{2}|20\d{2})", raw_date)
    return int(m.group(1)) if m else None


def classify_genres(genres: List[str]) -> Optional[str]:
    g_set = {g.strip().lower() for g in genres if g.strip()}
    if not g_set:
        return None
    if g_set & EXCLUDED_FANTASY_TAGS:
        return None
    if g_set & EXP_FICTION_GENRES:
        return "exp_fiction"
    if g_set & CTRL_NONFICTION_GENRES:
        return "ctrl_nonfiction"
    return None


def parse_fb2_bytes(data: bytes, source_label: str, only_original_ru: bool = True, max_year: int = 2000) -> Optional[Dict]:
    """Разбирает один FB2-документ из байтов и возвращает словарь для манифеста или None."""
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        return None

    title_info = None
    pub_info = None
    bodies: List[ET.Element] = []

    for elem in root:
        tag = strip_ns(elem.tag)
        if tag == "description":
            for desc_child in elem:
                dtag = strip_ns(desc_child.tag)
                if dtag == "title-info":
                    title_info = desc_child
                elif dtag == "publish-info":
                    pub_info = desc_child
        elif tag == "body":
            # Пропускаем сноски и примечания (<body name="notes"> / <body name="comments">)
            bname = (elem.attrib.get("name") or "").strip().lower()
            if bname not in ("notes", "comments", "footnotes"):
                bodies.append(elem)

    if title_info is None or not bodies:
        return None

    genres: List[str] = []
    authors: List[str] = []
    book_title = ""
    lang = ""
    src_lang = ""
    raw_date = ""

    for child in title_info:
        ctag = strip_ns(child.tag)
        if ctag == "genre" and child.text:
            genres.append(child.text.strip())
        elif ctag == "book-title" and child.text:
            book_title = child.text.strip()
        elif ctag == "lang" and child.text:
            lang = child.text.strip().lower()[:2]
        elif ctag == "src-lang" and child.text:
            src_lang = child.text.strip().lower()[:2]
        elif ctag == "date":
            raw_date = child.attrib.get("value") or (child.text or "")
        elif ctag == "author":
            parts = []
            for a_part in child:
                ptag = strip_ns(a_part.tag)
                if ptag in ("first-name", "middle-name", "last-name") and a_part.text:
                    parts.append(a_part.text.strip())
            if parts:
                authors.append(" ".join(parts))

    if not book_title or not authors:
        return None

    # Фильтр оригинального языка (защита от искажений художественного перевода)
    if only_original_ru:
        if lang != "ru":
            return None
        if src_lang and src_lang != "ru":
            return None

    source_type = classify_genres(genres)
    if source_type is None:
        return None

    year = extract_year(raw_date)
    if year is None and pub_info is not None:
        for p_child in pub_info:
            if strip_ns(p_child.tag) == "year" and p_child.text:
                year = extract_year(p_child.text)
                break

    if year is None or year > max_year or year < 1880:
        return None

    # Извлечение чистого текста из абзацев основного <body/>
    paragraphs: List[str] = []
    for body in bodies:
        for elem in body.iter():
            etag = strip_ns(elem.tag)
            if etag in ("p", "v", "subtitle", "text-author"):
                p_text = "".join(elem.itertext()).strip()
                if p_text:
                    paragraphs.append(p_text)

    full_text = clean_whitespace("\n".join(paragraphs))
    # Отсекаем сверхкороткие обрывки (< 3000 символов)
    if len(full_text) < 3000:
        return None

    author_str = ", ".join(authors[:3])
    dedup_key = f"{normalize_key(authors[0])}::{normalize_key(book_title)}"
    doc_hash = hashlib.sha1(dedup_key.encode("utf-8")).hexdigest()[:16]

    return {
        "dedup_key": dedup_key,
        "doc_id": f"fb2:{doc_hash}",
        "source_repo": "fb2_archive",
        "external_id": f"fb2_sha1:{doc_hash}",
        "source_type": source_type,
        "author": author_str,
        "title": book_title,
        "pub_date": f"{year}-01-01",
        "pub_year": year,
        "language": lang or "ru",
        "genres": genres,
        "source_file": source_label,
        "text": full_text,
    }


def iter_fb2_sources(input_path: Path, only_original_ru: bool = True, max_year: int = 2000) -> Iterator[Dict]:
    """Потоково обходит файл `.fb2`, архив `.zip` или директорию с архивами."""
    files_to_scan: List[Path] = []
    if input_path.is_file():
        files_to_scan = [input_path]
    elif input_path.is_dir():
        files_to_scan = sorted(list(input_path.rglob("*.zip")) + list(input_path.rglob("*.fb2")))

    for fpath in files_to_scan:
        if fpath.suffix.lower() == ".fb2":
            rec = parse_fb2_bytes(fpath.read_bytes(), fpath.name, only_original_ru=only_original_ru, max_year=max_year)
            if rec:
                yield rec
        elif fpath.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(fpath, "r") as zf:
                    for member in zf.namelist():
                        if member.lower().endswith(".fb2"):
                            raw = zf.read(member)
                            rec = parse_fb2_bytes(
                                raw,
                                f"{fpath.name}::{member}",
                                only_original_ru=only_original_ru,
                                max_year=max_year,
                            )
                            if rec:
                                yield rec
            except zipfile.BadZipFile:
                print(f"[WARN] Damaged zip skipped: {fpath}")


def main() -> None:
    parser = argparse.ArgumentParser(description="FB2 / ZIP Archive Adapter for Corpus A Manifest (v1.4.1)")
    parser.add_argument("--input", type=Path, required=True, help="Путь к .fb2, .zip архиву или папке с архивами")
    parser.add_argument("--output", type=Path, default=Path("corpus_a_fb2_manifest.jsonl"), help="Выходной JSONL-манифест")
    parser.add_argument("--allow-translations", action="store_true", help="Разрешить переводные книги (по умолчанию только оригинал RU)")
    parser.add_argument("--max-year", type=int, default=2000, help="Верхняя граница года публикации (по умолчанию 2000)")
    parser.add_argument("--limit", type=int, default=0, help="Максимум уникальных книг в манифесте (0 = без лимита)")
    args = parser.parse_args()

    seen_keys: Set[str] = set()
    counts = {"exp_fiction": 0, "ctrl_nonfiction": 0}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with args.output.open("w", encoding="utf-8") as out_f:
        for rec in iter_fb2_sources(
            args.input,
            only_original_ru=not args.allow_translations,
            max_year=args.max_year,
        ):
            dkey = rec.pop("dedup_key")
            if dkey in seen_keys:
                continue
            seen_keys.add(dkey)
            counts[rec["source_type"]] += 1
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            total = counts["exp_fiction"] + counts["ctrl_nonfiction"]
            if total % 100 == 0:
                print(f"[PROGRESS] Unique books kept: {total} (exp={counts['exp_fiction']}, ctrl={counts['ctrl_nonfiction']})")
            if args.limit and total >= args.limit:
                break

    print(f"[DONE] Saved manifest to {args.output}: exp_fiction={counts['exp_fiction']}, ctrl_nonfiction={counts['ctrl_nonfiction']}")


if __name__ == "__main__":
    main()
