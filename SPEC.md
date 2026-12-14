# SPEC.md — Спецификация форматов и протокола «Архив Прозрений» (v1.4.1)

## 1. Общие положения
Данная спецификация определяет единые схемы данных (Apache Parquet), правила нарезки исходных текстов, матрицу источников Корпуса Б и протокол воспроизводимости (`Provenance & Lineage`) для всех участников проекта *Speculative-to-Real*.

* **Версия стандарта:** `1.4.1`
* **Формат файлов:** Apache Parquet (сжатие `ZSTD`, уровень `3`).
* **Кодировка текста:** UTF-8, нормализация Unicode `NFC`.
* **Детерминированность идентификаторов:** `UUIDv5` на базе пространства имён `UUID_NAMESPACE_URL` (`6ba7b811-9dad-11d1-80b4-00c04fd430c8`).

---

## 2. Источники Корпуса Б (Наука и патенты, 1880–2026 гг.)
Для устранения хронологического перекоса в пользу post-1991 публикаций Корпус Б формируется из 5 открытых репозиториев с потоковой фильтрацией без скачивания полных дампов:

| `source_repo` | Охват | Поле даты приоритета (`pub_date`) | Внешний идентификатор (`external_id`) | Фильтрация доменов |
| :--- | :--- | :--- | :--- | :--- |
| `openalex` | 1893 — н.в. | `publication_date` | `doi:...` или `openalex:W...` | Физика, астрономия, инженерия, CS, материаловедение, биоинженерия/генетика/нейротех, энергетика + междисциплинарные пересечения (умное строительство, e-textiles, биогеоценозы, геоинженерия) |
| `arxiv` | 1991 — н.в. | `versions[0].created` (`v1`) | `arxiv:XXXX.XXXXX` | `astro-ph`, `gr-qc`, `quant-ph`, `physics.*`, `cs.AI`, `cs.RO`, `q-bio` |
| `patentsview` / `epo` | 1880 — н.в. | **`filing_date`** (дата заявки!) | `US...`, `EP...`, `SU...` | CPC/МПК (`B64`, `G21`, `H01M`, `H02J50`, `H04B`, `G01S`, `F41B6`, `F41H13`, `A61F`, `A61N`, `C12N`, `A01G31`, `B01D53` и др.). В текст включаются `abstract` + `claim_1` |
| `nasa_ntrs` | 1915 — н.в. | `distributionDate` / `created` | `ntrs:...` | Все открытые отчёты NACA/NASA |
| `osti` / `dtic` | 1940 — н.в. | `publication_date` | `osti:...` / `dtic:...` | Энергетика, ядерная физика, связь, оборонные НИОКР |

---

## 3. Правила смысловой нарезки (Chunking)
1. **Художественные тексты (`fiction`, `ctrl_nonfiction`):** разбиваются по границам предложений на фрагменты длиной **800–1200 символов** с перекрытием в **1 последнее предложение** предыдущего фрагмента.
2. **Научные статьи и патенты (`science`, `patent`):** заголовок + аннотация (плюс `claim_1` для патентов) сохраняются единым фрагментом (если длина ≤ 2500 символов) либо делятся по тем же правилам.
3. **Координаты (Provenance):** для каждого фрагмента вычисляются точные символьные смещения `char_start` и `char_end` относительно нормализованного текста исходного документа `doc_id`.
4. **Генерация `chunk_id`:**
   ```python
   chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source_repo}:{doc_id}:{char_start}:{char_end}"))
   ```

---

## 4. Схемы файлов Apache Parquet

### 4.1. Входной шард парсера (`shard_XXXX.parquet`)
| Поле | Тип PyArrow | Nullable | Описание |
| :--- | :--- | :--- | :--- |
| `chunk_id` | `string` | `False` | Детерминированный UUIDv5 фрагмента |
| `doc_id` | `string` | `False` | Внутренний ID документа в корпусе |
| `source_repo` | `string` | `False` | Репозиторий (`gutenberg`, `flibusta`, `openalex`, `arxiv`, `patentsview`, `nasa_ntrs`, `osti`, `dtic`) |
| `external_id` | `string` | `True` | Постоянный внешний ID (`DOI`, `arXiv ID`, `Patent ID`, `ISBN`) |
| `source_type` | `string` | `False` | `exp_fiction`, `ctrl_nonfiction`, `science`, `patent` |
| `author` | `string` | `False` | Автор(ы) произведения или публикации |
| `author_stem_bg` | `bool` | `True` | Наличие профильного естественно-научного/инженерного образования |
| `title` | `string` | `False` | Название произведения, статьи или патента |
| `pub_date` | `string` | `False` | Точная дата приоритета/публикации (`YYYY-MM-DD`) |
| `pub_year` | `int16` | `False` | Год публикации (для быстрой фильтрации) |
| `char_start` | `int32` | `False` | Начальное символьное смещение в документе |
| `char_end` | `int32` | `False` | Конечное символьное смещение в документе |
| `text` | `string` | `False` | Нормализованный текст фрагмента |
| `meta_json` | `string` | `True` | Дополнительные технические метаданные (коды CPC/МПК, категории arXiv, версия препринта) |

### 4.2. Выходной файл воркера (`result_XXXX.parquet`)
Для обеспечения мгновенной воспроизводимости и проверки без повторного сканирования корпуса в результат воркера встраиваются координаты и сам исходный текст фрагмента:

| Поле | Тип PyArrow | Nullable | Описание |
| :--- | :--- | :--- | :--- |
| `chunk_id` | `string` | `False` | Соответствует `shard_XXXX.parquet` |
| `doc_id` | `string` | `False` | Идентификатор исходного документа |
| `source_repo` | `string` | `False` | Репозиторий-источник |
| `external_id` | `string` | `True` | Внешний идентификатор (`DOI` / `arXiv` / `Patent ID`) |
| `pub_date` | `string` | `False` | Дата публикации (`YYYY-MM-DD`) |
| `pub_year` | `int16` | `False` | Год публикации |
| `char_start` | `int32` | `False` | Смещение начала фрагмента |
| `char_end` | `int32` | `False` | Смещение конца фрагмента |
| `source_text` | `string` | `False` | Встроенный исходный текст фрагмента (для прямого аудита) |
| `purpose` | `string` | `True` | Слот 1: прикладная функция / наблюдаемый эффект |
| `environment` | `string` | `True` | Слот 2: физическая/биологическая среда и носитель |
| `working_principle` | `string` | `True` | Слот 3: причинно-следственный механизм (`воздействие -> механизм -> эффект`) |
| `limits` | `string` | `True` | Слот 4: граничные параметры, масштабы, ограничения |
| `has_working_principle` | `bool` | `False` | Флаг допуска (`True`, если `working_principle` не `null`) |
| `vec_func` | `list<float16>[1024]` | `True` | L2-вектор поля `purpose` (`BAAI/bge-m3`) |
| `vec_phys` | `list<float16>[1024]` | `True` | L2-вектор поля `environment` (`BAAI/bge-m3`) |
| `vec_caus` | `list<float16>[1024]` | `True` | L2-вектор поля `working_principle` (`BAAI/bge-m3`) |
| `vec_param` | `list<float16>[1024]` | `True` | L2-вектор поля `limits` (`BAAI/bge-m3`) |
| `worker_version` | `string` | `False` | Версия клиента (например, `1.4.1`) |

### 4.3. Итоговый датасет координатора (`matches_validated.parquet`)
| Поле | Тип PyArrow | Nullable | Описание |
| :--- | :--- | :--- | :--- |
| `fiction_chunk_id` | `string` | `False` | ID фрагмента художественного текста |
| `fiction_external_id` | `string` | `True` | ISBN / ID книги |
| `fiction_pub_date` | `string` | `False` | Дата публикации книги (`YYYY-MM-DD`) |
| `fiction_coords` | `string` | `False` | Координаты `doc_id:char_start-char_end` |
| `fiction_text` | `string` | `False` | Встроенный текст фрагмента книги |
| `fiction_slots_json` | `string` | `False` | Извлечённые 4 слота художественного фрагмента |
| `science_chunk_id` | `string` | `False` | ID фрагмента статьи или патента |
| `science_repo` | `string` | `False` | Репозиторий (`openalex`, `arxiv`, `patentsview`, `nasa_ntrs`, `osti`, `dtic`) |
| `science_external_id` | `True` | `True` | `DOI` / `arXiv ID` / `Patent ID` |
| `science_pub_date` | `string` | `False` | Дата приоритета/публикации (`YYYY-MM-DD`, строго `> fiction_pub_date`) |
| `science_coords` | `string` | `False` | Координаты `doc_id:char_start-char_end` |
| `science_text` | `string` | `False` | Встроенный текст научного абстракта / формулы патента |
| `science_slots_json` | `string` | `False` | Извлечённые 4 слота научного фрагмента |
| `sim_func` | `float32` | `False` | Косинусное сходство по слоту `purpose` (`0.0`, если `null`) |
| `sim_phys` | `float32` | `False` | Косинусное сходство по слоту `environment` (`0.0`, если `null`) |
| `sim_caus` | `float32` | `False` | Косинусное сходство по слоту `working_principle` |
| `sim_param` | `float32` | `False` | Косинусное сходство по слоту `limits` (`0.0`, если `null`) |
| `fidelity_score` | `float32` | `False` | Взвешенный индекс $S_{	ext{mech}}$ (знаменатель фиксирован `1.0`) |
| `reranker_score` | `float32` | `False` | Логит/вероятность кросс-энкодера `BAAI/bge-reranker-v2-m3` |
| `novelty_factor` | `float32` | `False` | Коэффициент новизны $K_{	ext{nov}} \in \{0.0, 0.5, 1.0\}$ по поиску `<= fiction_pub_date` |
| `prior_art_external_id` | `string` | `True` | Ссылка на найденный *prior-art* (если $K_{	ext{nov}} < 1.0$) |
| `foresight_index` | `float32` | `False` | Итоговый индекс прозрения $FI = S_{	ext{mech}} 	imes K_{	ext{nov}}$ |
