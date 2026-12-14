#!/usr/bin/env python3
"""
audit_viewer.py — Генератор автономного однофайлового HTML-просмотрщика
для визуального аудита и Error Analysis файла `matches_validated.parquet` (SPEC.md v1.4.1).

Функции:
- Считывает `matches_validated.parquet`, сортирует по убыванию Foresight Index (FI)
  или S_mech и берёт Top-N записей (по умолчанию 250).
- Формирует полностью автономный HTML-файл (без внешних CDN/CSS/JS) со встроенным
  поиском по тексту, фильтрами по порогу S_mech, коэффициенту новизны K_nov и репозиторию,
  сравнением Side-by-Side (фрагмент книги <-> научный источник + 4 извлечённых слота)
  и кнопками разметки (Валидно / Ложное срабатывание / Спорный prior-art) с экспортом в JSON.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List

import pyarrow.parquet as pq


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Архив Прозрений — Аудит совпадений (v1.4.1)</title>
<style>
  :root {
    --bg: #f4f6f9;
    --card: #ffffff;
    --text: #1e293b;
    --muted: #64748b;
    --border: #cbd5e1;
    --accent: #2563eb;
    --good: #16a34a;
    --warn: #d97706;
    --bad: #dc2626;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
  }
  header {
    background: #0f172a;
    color: #f8fafc;
    padding: 16px 24px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
  }
  header h1 { margin: 0; font-size: 18px; }
  .toolbar {
    background: var(--card);
    border-bottom: 1px solid var(--border);
    padding: 12px 24px;
    display: flex;
    flex-wrap: wrap;
    gap: 12px;
    align-items: center;
    position: sticky;
    top: 0;
    z-index: 10;
  }
  .toolbar input, .toolbar select, .toolbar button {
    padding: 6px 10px;
    border: 1px solid var(--border);
    border-radius: 6px;
    font-size: 13px;
  }
  .toolbar input[type="text"] { min-width: 240px; }
  .btn-primary {
    background: var(--accent);
    color: #fff;
    border: none;
    cursor: pointer;
    font-weight: 600;
  }
  .btn-primary:hover { opacity: 0.9; }
  .stats-bar {
    padding: 10px 24px;
    font-size: 13px;
    color: var(--muted);
  }
  .container {
    max-width: 1400px;
    margin: 0 auto;
    padding: 12px 24px 48px;
  }
  .card {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin-bottom: 16px;
    overflow: hidden;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
  }
  .card-header {
    background: #f8fafc;
    border-bottom: 1px solid var(--border);
    padding: 10px 16px;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 8px;
  }
  .badges { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .badge {
    padding: 3px 8px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: #e2e8f0;
    color: #334155;
  }
  .badge-fi { background: #dbeafe; color: #1d4ed8; }
  .badge-nov-1 { background: #dcfce7; color: #15803d; }
  .badge-nov-05 { background: #fef3c7; color: #b45309; }
  .badge-nov-0 { background: #fee2e2; color: #b91c1c; }
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
    padding: 16px;
  }
  @media (max-width: 900px) {
    .grid-2 { grid-template-columns: 1fr; }
  }
  .pane h3 {
    margin: 0 0 6px;
    font-size: 14px;
    color: #0f172a;
  }
  .meta-line {
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 8px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .raw-text {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 6px;
    padding: 10px;
    font-size: 13px;
    max-height: 220px;
    overflow-y: auto;
    white-space: pre-wrap;
    margin-bottom: 10px;
  }
  .slots-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
  }
  .slots-table th, .slots-table td {
    border: 1px solid #e2e8f0;
    padding: 6px 8px;
    text-align: left;
    vertical-align: top;
  }
  .slots-table th { background: #f1f5f9; width: 135px; }
  .card-footer {
    border-top: 1px solid var(--border);
    padding: 10px 16px;
    background: #fcfcfd;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 12px;
  }
  .audit-btns button {
    padding: 5px 10px;
    border-radius: 6px;
    border: 1px solid var(--border);
    background: #fff;
    cursor: pointer;
    font-size: 12px;
    margin-right: 4px;
  }
  .audit-btns button.active-valid { background: var(--good); color: #fff; border-color: var(--good); }
  .audit-btns button.active-fp { background: var(--bad); color: #fff; border-color: var(--bad); }
  .audit-btns button.active-prior { background: var(--warn); color: #fff; border-color: var(--warn); }
</style>
</head>
<body>

<header>
  <h1>Архив Прозрений (Speculative-to-Real) — Аудит находок v1.4.1</h1>
  <div id="headerSummary">Загрузка...</div>
</header>

<div class="toolbar">
  <input type="text" id="searchInput" placeholder="Поиск по тексту, слотам, ID или DOI...">
  <label>Мин. S_mech:
    <input type="number" id="minSmech" step="0.05" min="0" max="1" value="0.0" style="width:72px;">
  </label>
  <label>Новизна K_nov:
    <select id="novFilter">
      <option value="all">Все значения</option>
      <option value="1.0">1.0 (Оригинальное)</option>
      <option value="0.5">0.5 (Синтез)</option>
      <option value="0.0">0.0 (Prior-art)</option>
    </select>
  </label>
  <label>Статус аудита:
    <select id="auditFilter">
      <option value="all">Все</option>
      <option value="unreviewed">Не проверено</option>
      <option value="valid">Валидно</option>
      <option value="false_positive">Ложное срабатывание</option>
      <option value="prior_art_missed">Пропущен prior-art</option>
    </select>
  </label>
  <button class="btn-primary" onclick="exportAudit()">Экспорт разметки (JSON)</button>
</div>

<div class="stats-bar" id="statsBar"></div>
<div class="container" id="cardsContainer"></div>

<script>
const MATCHES_DATA = __DATA_JSON__;
const STORAGE_KEY = "speculative_to_real_audit_v141";
let auditLabels = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");

function esc(str) {
  if (str === null || str === undefined) return "<em style='color:#94a3b8'>null</em>";
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function setLabel(pairKey, label) {
  if (auditLabels[pairKey] === label) {
    delete auditLabels[pairKey];
  } else {
    auditLabels[pairKey] = label;
  }
  localStorage.setItem(STORAGE_KEY, JSON.stringify(auditLabels));
  render();
}

function exportAudit() {
  const payload = {
    exported_at: new Date().toISOString(),
    total_reviewed: Object.keys(auditLabels).length,
    labels: auditLabels
  };
  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "manual_audit_labels.json";
  a.click();
  URL.revokeObjectURL(url);
}

function render() {
  const q = document.getElementById("searchInput").value.trim().toLowerCase();
  const minS = parseFloat(document.getElementById("minSmech").value) || 0;
  const novF = document.getElementById("novFilter").value;
  const audF = document.getElementById("auditFilter").value;

  const filtered = MATCHES_DATA.filter(item => {
    if (item.fidelity_score < minS) return false;
    if (novF !== "all" && String(item.novelty_factor.toFixed(1)) !== novF) return false;

    const pKey = item.fiction_chunk_id + "__" + item.science_chunk_id;
    const lbl = auditLabels[pKey] || "unreviewed";
    if (audF !== "all" && lbl !== audF) return false;

    if (q) {
      const hay = [
        item.fiction_text, item.science_text,
        item.fiction_slots_json, item.science_slots_json,
        item.science_external_id, item.fiction_external_id,
        item.science_repo
      ].join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  document.getElementById("headerSummary").textContent =
    `Всего в отчёте: ${MATCHES_DATA.length} | Размечено: ${Object.keys(auditLabels).length}`;
  document.getElementById("statsBar").textContent =
    `Показано записей: ${filtered.length} из ${MATCHES_DATA.length}`;

  const container = document.getElementById("cardsContainer");
  container.innerHTML = filtered.map((item, idx) => {
    const pKey = item.fiction_chunk_id + "__" + item.science_chunk_id;
    const lbl = auditLabels[pKey] || "";
    const fSlots = JSON.parse(item.fiction_slots_json || "{}");
    const sSlots = JSON.parse(item.science_slots_json || "{}");

    const novClass = item.novelty_factor >= 1.0 ? "badge-nov-1" : (item.novelty_factor >= 0.5 ? "badge-nov-05" : "badge-nov-0");
    const deltaYears = parseInt(item.science_pub_date.slice(0, 4)) - parseInt(item.fiction_pub_date.slice(0, 4));

    return `
      <div class="card">
        <div class="card-header">
          <div class="badges">
            <span class="badge">#${idx + 1}</span>
            <span class="badge badge-fi">FI = ${item.foresight_index.toFixed(3)}</span>
            <span class="badge">S_mech = ${item.fidelity_score.toFixed(3)}</span>
            <span class="badge">Rerank = ${item.reranker_score.toFixed(3)}</span>
            <span class="badge ${novClass}">K_nov = ${item.novelty_factor.toFixed(1)}</span>
            <span class="badge">Лаг: +${deltaYears} лет (${esc(item.fiction_pub_date)} → ${esc(item.science_pub_date)})</span>
          </div>
          <div class="meta-line">
            sim: func=${item.sim_func.toFixed(2)} | phys=${item.sim_phys.toFixed(2)} | caus=${item.sim_caus.toFixed(2)} | param=${item.sim_param.toFixed(2)}
          </div>
        </div>

        <div class="grid-2">
          <div class="pane">
            <h3>Художественный источник (T₁: ${esc(item.fiction_pub_date)})</h3>
            <div class="meta-line">ID: ${esc(item.fiction_external_id)} | Coords: ${esc(item.fiction_coords)}</div>
            <div class="raw-text">${esc(item.fiction_text)}</div>
            <table class="slots-table">
              <tr><th>Purpose (0.15)</th><td>${esc(fSlots.purpose)}</td></tr>
              <tr><th>Environment (0.35)</th><td>${esc(fSlots.environment)}</td></tr>
              <tr><th>Mechanism (0.35)</th><td>${esc(fSlots.working_principle)}</td></tr>
              <tr><th>Limits (0.15)</th><td>${esc(fSlots.limits)}</td></tr>
            </table>
          </div>

          <div class="pane">
            <h3>Наука / Патент (T₂: ${esc(item.science_pub_date)})</h3>
            <div class="meta-line">Repo: ${esc(item.science_repo)} | ID: ${esc(item.science_external_id)} | Coords: ${esc(item.science_coords)}</div>
            <div class="raw-text">${esc(item.science_text)}</div>
            <table class="slots-table">
              <tr><th>Purpose (0.15)</th><td>${esc(sSlots.purpose)}</td></tr>
              <tr><th>Environment (0.35)</th><td>${esc(sSlots.environment)}</td></tr>
              <tr><th>Mechanism (0.35)</th><td>${esc(sSlots.working_principle)}</td></tr>
              <tr><th>Limits (0.15)</th><td>${esc(sSlots.limits)}</td></tr>
            </table>
          </div>
        </div>

        <div class="card-footer">
          <div>
            <strong>Prior-art (T₀ ≤ T₁):</strong> ${esc(item.prior_art_external_id)}
          </div>
          <div class="audit-btns">
            <button class="${lbl === 'valid' ? 'active-valid' : ''}" onclick="setLabel('${pKey}', 'valid')">✓ Валидное прозрение</button>
            <button class="${lbl === 'false_positive' ? 'active-fp' : ''}" onclick="setLabel('${pKey}', 'false_positive')">✕ Ложное срабатывание</button>
            <button class="${lbl === 'prior_art_missed' ? 'active-prior' : ''}" onclick="setLabel('${pKey}', 'prior_art_missed')">! Пропущен prior-art</button>
          </div>
        </div>
      </div>
    `;
  }).join("");
}

document.getElementById("searchInput").addEventListener("input", render);
document.getElementById("minSmech").addEventListener("input", render);
document.getElementById("novFilter").addEventListener("change", render);
document.getElementById("auditFilter").addEventListener("change", render);
render();
</script>
</body>
</html>
"""


def build_html_report(matches_path: Path, output_html: Path, top_n: int = 250, sort_by: str = "foresight_index") -> None:
    table = pq.read_table(matches_path)
    rows: List[Dict] = table.to_pylist()
    rows.sort(key=lambda r: float(r.get(sort_by) or 0.0), reverse=True)
    subset = rows[:top_n]

    data_json = json.dumps(subset, ensure_ascii=False).replace("</script>", "<\/script>")
    final_html = HTML_TEMPLATE.replace("__DATA_JSON__", data_json)

    output_html.parent.mkdir(parents=True, exist_ok=True)
    output_html.write_text(final_html, encoding="utf-8")
    print(f"[OK] Standalone audit viewer saved to {output_html} ({len(subset)} top records sorted by {sort_by})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone HTML Audit Viewer for matches_validated.parquet")
    parser.add_argument("--input", type=Path, required=True, help="Путь к matches_validated.parquet")
    parser.add_argument("--output", type=Path, default=Path("audit_report_v141.html"), help="Выходной HTML-файл")
    parser.add_argument("--top-n", type=int, default=250, help="Сколько лучших совпадений включить в отчёт")
    parser.add_argument("--sort-by", choices=["foresight_index", "fidelity_score", "reranker_score"], default="foresight_index")
    args = parser.parse_args()

    build_html_report(args.input, args.output, top_n=args.top_n, sort_by=args.sort_by)


if __name__ == "__main__":
    main()
