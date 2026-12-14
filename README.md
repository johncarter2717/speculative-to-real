# Архив Прозрений (Speculative-to-Real, v1.4.1)

Воспроизводимый вычислительный эксперимент на стыке *Literature-Based Discovery* (LBD), *Digital Humanities* и истории науки. Проект количественно проверяет способность научной фантастики предсказывать проверяемые физические, биологические и технологические механизмы до их появления в рецензируемой науке и патентах, исключая ошибку выжившего и популяризацию *prior-art*.

---

## 1. Архитектура пайплайна (v1.4.1)

1. **Единое шардирование и контроль происхождения (`Provenance`):**
   * Тексты разбиваются эталонными парсерами на смысловые фрагменты с детерминированными `UUIDv5`, символьными смещениями (`char_start`, `char_end`), точными датами приоритета (`pub_date` в формате `YYYY-MM-DD`) и постоянными внешними идентификаторами (`DOI`, `arXiv ID`, `Patent ID`).
2. **Структурированная экстракция (Адаптированная ТРИЗ-онтология + Strict Null Policy):**
   * Локальная LLM (`Qwen2.5-7B-Instruct` / `Llama-3.1-8B-Instruct`, `temperature = 0.0`, `seed = 42`, GBNF-грамматика) раскладывает каждый фрагмент на 4 слота: `purpose`, `environment`, `working_principle`, `limits`.
   * Если физико-технический механизм не описан, `working_principle` принудительно принимает значение `null`, а фрагмент исключается из кандидатов на совпадение.
3. **Мультивекторная индексация и скоринг:**
   * Непустые слоты векторизуются через `BAAI/bge-m3` (`1024 dim`, L2-нормализация, `float16`) и сохраняются как 4 именованных вектора в **Qdrant** (`vec_func`, `vec_phys`, `vec_caus`, `vec_param`).
   * Итоговый индекс механического соответствия $S_{\text{mech}}$ вычисляется как взвешенное скалярное произведение с фиксированным знаменателем (`0.15 / 0.35 / 0.35 / 0.15`), после чего Top-10 кандидатов проходят кросс-энкодер **`BAAI/bge-reranker-v2-m3`**.
4. **Двухосевая оценка ($S_{\text{mech}} \times K_{\text{nov}}$):**
   * Поиск строго в будущее ($T_2 > T_1$) формирует $S_{\text{mech}}$.
   * Обратный поиск в прошлое ($T_0 \le T_1$) по научным статьям и патентам определяет коэффициент хронологической новизны $K_{\text{nov}} \in \{0.0, 0.5, 1.0\}$.

---

## 2. Структура репозитория

```text
speculative-to-real/
├── docs/
│   ├── speculative-to-real-protocol-v1.4.md   # Пререгистрация гипотез (H0/H1) и Stage-Gate план
│   ├── SPEC.md                                # Спецификация схем Apache Parquet и источников (v1.4.1)
│   ├── extraction_prompt_v14.md               # Системный промпт экстрактора (адаптированная ТРИЗ-онтология)
│   ├── corpus_a_protocol.md                   # Регламент стратифицированной балансировки Корпуса А
│   └── stage0_annotation_protocol.md          # Инструкция по слепой разметке и расчёту Альфы Криппендорфа
├── schemas/
│   └── extraction_v14.gbnf                    # GBNF-грамматика строгого JSON-вывода (4 слота)
├── validation/
│   ├── sanity_check_template_v14.jsonl        # Полярные синтетические тесты (Positive / Null-Trap / Hard-Neg)
│   ├── stage0_blind_annotation_sheet.csv      # Бланк слепой разметки для 3 экспертов (30 контрольных пар)
│   └── stage0_gold_reference.csv              # Эталонный ключ проверки Этапа 0
├── pipelines/
│   ├── fb2_archive_adapter.py                 # Потоковый адаптер-парсер .fb2 / .zip для Корпуса А
│   ├── corpus_a_builder.py                    # Верификация дат и STEM-образования (Wikidata) + балансировка 1:1
│   ├── corpus_b_stream_collector.py           # Потоковый сборщик Корпуса Б (OpenAlex, arXiv, PatentsView)
│   ├── reference_parser.py                    # Базовый эталонный парсер JSONL -> shard_XXXX.parquet
│   ├── worker_v14.py                          # Клиент-воркер экстракции (LLM) и векторизации (bge-m3)
│   ├── coordinator_server.py                  # FastAPI-сервер выдачи шардов и перекрёстной проверки 10%
│   ├── coordinator_v14.py                     # Индексация Qdrant, реранкинг и аудит prior-art
│   ├── run_stage1_multivector_v14.py          # Скрипт калибровки порогов и прогона Sanity Check
│   ├── analyze_pilot_v14.py                   # Статистическая проверка гипотез H0 vs H1 (Этап 2)
│   └── audit_viewer.py                        # Генератор автономного HTML-просмотрщика находок
├── deploy/
│   ├── docker-compose.yml                     # Qdrant + TEI (BAAI/bge-m3 и BAAI/bge-reranker-v2-m3)
│   └── qdrant_multivector_setup.py            # Инициализация коллекции Qdrant с 4 именованными векторами
├── .gitignore
├── requirements.txt
├── LICENSE                                    # MIT (код) / CC BY 4.0 (датасеты и протоколы)
└── README.md
```

---

## 3. Быстрый старт

### Шаг 1. Подготовка окружения и сервисов
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Запуск Qdrant и сервисов эмбеддингов/реранкера
docker compose -f deploy/docker-compose.yml up -d
python deploy/qdrant_multivector_setup.py
```

### Шаг 2. Этап 0 и Этап 1 (Валидация измерительного инструмента)
1. Проведите слепую разметку `validation/stage0_blind_annotation_sheet.csv` тремя экспертами и убедитесь, что Альфа Криппендорфа $\alpha \ge 0.75$.
2. Запустите входной *Sanity Check* и калибровку порогов:
```bash
python pipelines/run_stage1_multivector_v14.py \
  --sanity validation/sanity_check_template_v14.jsonl \
  --gold validation/stage0_gold_reference.csv
```

### Шаг 3. Сборка Корпуса А и Корпуса Б
```bash
# 1. Извлечение и дедупликация книг из архивов .fb2/.zip
python pipelines/fb2_archive_adapter.py --input /path/to/fb2_archive --output data/corpA_raw.jsonl

# 2. Проверка первых дат, STEM-бэкграунда (Wikidata) и балансировка 1:1
python pipelines/corpus_a_builder.py --manifest data/corpA_raw.jsonl --output-dir data/shards

# 3. Потоковый сбор Корпуса Б (пример для arXiv и OpenAlex)
python pipelines/corpus_b_stream_collector.py --source arxiv --input /path/to/arxiv-metadata.json --output-dir data/shards
```

### Шаг 4. Обработка шардов и аудит результатов
```bash
# Обработка шарда воркером
python pipelines/worker_v14.py \
  --shard data/shards/shard_0000.parquet \
  --output data/results/result_0000.parquet \
  --grammar schemas/extraction_v14.gbnf

# Поиск в будущее (T2 > T1), реранкинг и проверка prior-art (T0 <= T1)
python pipelines/coordinator_v14.py \
  --shards-dir data/results \
  --output data/matches_validated.parquet

# Генерация автономного HTML-отчёта для ручного аудита топ-250 находок
python pipelines/audit_viewer.py \
  --input data/matches_validated.parquet \
  --output data/audit_report_v141.html

# Статистическая проверка гипотез H0 vs H1
python pipelines/analyze_pilot_v14.py \
  --matches data/matches_validated.parquet \
  --shards-dir data/shards
```

---

## 4. Лицензирование
* Исходный код пайплайна распространяется под лицензией **MIT**.
* Протоколы, валидационные наборы и производные датасеты распространяются под лицензией **CC BY 4.0**.
