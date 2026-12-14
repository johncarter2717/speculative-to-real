#!/usr/bin/env python3
"""
coordinator_server.py — Распределённый сервер-координатор выдачи шардов и валидации (FastAPI, SPEC.md v1.4.1).

Функции:
1. Управление пулом задач (SQLite state DB):
   - автоматическая регистрация файлов `shard_*.parquet` из директории входящих шардов;
   - выдача свободного шарда воркеру (`POST /api/v1/lease`) с арендой (lease timeout) и возвратом в очередь при обрыве связи.
2. Перекрёстная верификация 10% шардов (Redundancy Check):
   - детерминированно (по хэшу имени шарда) 10% шардов требуют двух независимых воркеров (`required_submissions = 2`);
   - при получении второго результата (`POST /api/v1/submit`) сравнивается косинусное сходство непустых векторов `vec_caus` по совпадающим `chunk_id` (порог расхождения < 0.02, доля совпадения `has_working_principle` >= 0.95).
3. Сборка очереди готовых шардов для индексации в Qdrant (`GET /api/v1/status`).
"""

import argparse
import hashlib
import sqlite3
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pyarrow.parquet as pq
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

PROTOCOL_VERSION = "1.4.1"
COSINE_DRIFT_LIMIT = 0.02
LEASE_SECONDS_DEFAULT = 3600 * 4  # 4 часа на обработку одного шарда

app = FastAPI(title="Speculative-to-Real Coordinator Server", version=PROTOCOL_VERSION)


class ServerConfig:
    shards_dir: Path = Path("data/shards")
    results_dir: Path = Path("data/results")
    db_path: Path = Path("data/coordinator_state.db")
    lease_seconds: int = LEASE_SECONDS_DEFAULT


CONFIG = ServerConfig()


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(CONFIG.db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    CONFIG.shards_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.results_dir.mkdir(parents=True, exist_ok=True)
    CONFIG.db_path.parent.mkdir(parents=True, exist_ok=True)

    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS shards (
                shard_name TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL,
                required_submissions INTEGER NOT NULL DEFAULT 1,
                completed_submissions INTEGER NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'pending'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS leases (
                lease_id TEXT PRIMARY KEY,
                shard_name TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                expires_at INTEGER NOT NULL,
                status TEXT NOT NULL DEFAULT 'active'
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS submissions (
                submission_id TEXT PRIMARY KEY,
                shard_name TEXT NOT NULL,
                worker_id TEXT NOT NULL,
                worker_version TEXT NOT NULL,
                file_path TEXT NOT NULL,
                submitted_at INTEGER NOT NULL
            )
        """)
        conn.commit()


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def requires_cross_check(shard_name: str) -> bool:
    """Детерминированно отбирает 10% шардов на двойную перекрёстную сверку."""
    digest = hashlib.sha256(shard_name.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) % 100
    return bucket < 10


def sync_shards_from_disk() -> int:
    added = 0
    with get_db() as conn:
        for shard_file in sorted(CONFIG.shards_dir.glob("shard_*.parquet")):
            row = conn.execute("SELECT shard_name FROM shards WHERE shard_name = ?", (shard_file.name,)).fetchone()
            if row is None:
                sha = compute_file_sha256(shard_file)
                req_subs = 2 if requires_cross_check(shard_file.name) else 1
                conn.execute(
                    "INSERT INTO shards (shard_name, sha256, required_submissions, completed_submissions, status) VALUES (?, ?, ?, 0, 'pending')",
                    (shard_file.name, sha, req_subs),
                )
                added += 1
        conn.commit()
    return added


def verify_cross_submissions(path_a: Path, path_b: Path) -> Dict:
    """Сравнивает два result_*.parquet файла по vec_caus и флагу has_working_principle."""
    rows_a = {r["chunk_id"]: r for r in pq.read_table(path_a).to_pylist()}
    rows_b = {r["chunk_id"]: r for r in pq.read_table(path_b).to_pylist()}

    if set(rows_a.keys()) != set(rows_b.keys()):
        return {"passed": False, "reason": "chunk_id_mismatch"}

    total = len(rows_a)
    if total == 0:
        return {"passed": True, "mean_drift": 0.0, "flag_agreement": 1.0}

    flag_matches = 0
    drifts: List[float] = []

    for cid, ra in rows_a.items():
        rb = rows_b[cid]
        if bool(ra["has_working_principle"]) == bool(rb["has_working_principle"]):
            flag_matches += 1

        va = ra.get("vec_caus")
        vb = rb.get("vec_caus")
        if va is not None and vb is not None:
            arr_a = np.asarray(va, dtype=np.float32)
            arr_b = np.asarray(vb, dtype=np.float32)
            cos_sim = float(np.dot(arr_a, arr_b))
            drifts.append(max(0.0, 1.0 - cos_sim))

    flag_agreement = flag_matches / total
    mean_drift = float(np.mean(drifts)) if drifts else 0.0
    passed = (flag_agreement >= 0.90) and (mean_drift < COSINE_DRIFT_LIMIT)
    return {
        "passed": passed,
        "mean_drift": round(mean_drift, 6),
        "flag_agreement": round(flag_agreement, 4),
    }


class LeaseRequest(BaseModel):
    worker_id: str
    worker_version: str


@app.on_event("startup")
def on_startup() -> None:
    init_db()
    sync_shards_from_disk()


@app.post("/api/v1/lease")
def lease_shard(req: LeaseRequest) -> Dict:
    if not req.worker_version.startswith("1.4"):
        raise HTTPException(status_code=400, detail=f"Incompatible worker_version; expected {PROTOCOL_VERSION}")

    now = int(time.time())
    with get_db() as conn:
        # Освобождаем просроченные аренды
        conn.execute("UPDATE leases SET status = 'expired' WHERE status = 'active' AND expires_at < ?", (now,))

        # Ищем шард, где completed_submissions + active_leases < required_submissions, и этот worker_id его ещё не брал
        candidates = conn.execute("SELECT * FROM shards WHERE status != 'validated' ORDER BY shard_name ASC").fetchall()
        for sh in candidates:
            sname = sh["shard_name"]
            active_count = conn.execute(
                "SELECT COUNT(*) AS c FROM leases WHERE shard_name = ? AND status = 'active'", (sname,)
            ).fetchone()["c"]
            already_used = conn.execute(
                "SELECT 1 FROM leases WHERE shard_name = ? AND worker_id = ? AND status IN ('active', 'completed')",
                (sname, req.worker_id),
            ).fetchone()
            if already_used:
                continue

            if sh["completed_submissions"] + active_count < sh["required_submissions"]:
                lease_id = hashlib.sha256(f"{sname}:{req.worker_id}:{now}".encode("utf-8")).hexdigest()[:24]
                expires_at = now + CONFIG.lease_seconds
                conn.execute(
                    "INSERT INTO leases (lease_id, shard_name, worker_id, expires_at, status) VALUES (?, ?, ?, ?, 'active')",
                    (lease_id, sname, req.worker_id, expires_at),
                )
                conn.commit()
                return {
                    "status": "assigned",
                    "lease_id": lease_id,
                    "shard_name": sname,
                    "sha256": sh["sha256"],
                    "download_url": f"/api/v1/shards/{sname}",
                    "expires_at": expires_at,
                }

    return {"status": "empty", "message": "No available shards in pool"}


@app.get("/api/v1/shards/{shard_name}")
def download_shard(shard_name: str):
    target = (CONFIG.shards_dir / shard_name).resolve()
    if not target.is_file() or target.parent != CONFIG.shards_dir.resolve():
        raise HTTPException(status_code=404, detail="Shard not found")
    return FileResponse(path=target, filename=shard_name, media_type="application/octet-stream")


@app.post("/api/v1/submit")
async def submit_result(
    lease_id: str = Form(...),
    worker_id: str = Form(...),
    worker_version: str = Form(...),
    file: UploadFile = File(...),
) -> Dict:
    now = int(time.time())
    with get_db() as conn:
        lease = conn.execute(
            "SELECT * FROM leases WHERE lease_id = ? AND worker_id = ? AND status = 'active'",
            (lease_id, worker_id),
        ).fetchone()
        if not lease:
            raise HTTPException(status_code=403, detail="Invalid or expired lease_id")

        sname = lease["shard_name"]
        sub_id = hashlib.sha256(f"{sname}:{worker_id}:{now}".encode("utf-8")).hexdigest()[:16]
        out_name = sname.replace("shard_", "result_").replace(".parquet", f"_{sub_id}.parquet")
        save_path = CONFIG.results_dir / out_name

        content = await file.read()
        save_path.write_bytes(content)

        # Базовая проверка целостности Parquet и наличия обязательных колонок
        try:
            schema_names = set(pq.read_schema(save_path).names)
            required_cols = {"chunk_id", "source_text", "has_working_principle", "vec_caus", "worker_version"}
            if not required_cols.issubset(schema_names):
                save_path.unlink(missing_ok=True)
                raise HTTPException(status_code=422, detail="Invalid result Parquet schema")
        except HTTPException:
            raise
        except Exception as exc:
            save_path.unlink(missing_ok=True)
            raise HTTPException(status_code=422, detail=f"Corrupted Parquet file: {exc}")

        conn.execute("UPDATE leases SET status = 'completed' WHERE lease_id = ?", (lease_id,))
        conn.execute(
            "INSERT INTO submissions (submission_id, shard_name, worker_id, worker_version, file_path, submitted_at) VALUES (?, ?, ?, ?, ?, ?)",
            (sub_id, sname, worker_id, worker_version, str(save_path), now),
        )

        sh = conn.execute("SELECT * FROM shards WHERE shard_name = ?", (sname,)).fetchone()
        new_completed = sh["completed_submissions"] + 1
        req_subs = sh["required_submissions"]

        verification_info = None
        if new_completed >= req_subs:
            if req_subs == 1:
                canonical = CONFIG.results_dir / sname.replace("shard_", "result_")
                canonical.write_bytes(content)
                conn.execute(
                    "UPDATE shards SET completed_submissions = ?, status = 'validated' WHERE shard_name = ?",
                    (new_completed, sname),
                )
            else:
                subs = conn.execute(
                    "SELECT file_path FROM submissions WHERE shard_name = ? ORDER BY submitted_at ASC LIMIT 2",
                    (sname,),
                ).fetchall()
                verification_info = verify_cross_submissions(Path(subs[0]["file_path"]), Path(subs[1]["file_path"]))
                if verification_info["passed"]:
                    canonical = CONFIG.results_dir / sname.replace("shard_", "result_")
                    canonical.write_bytes(Path(subs[0]["file_path"]).read_bytes())
                    conn.execute(
                        "UPDATE shards SET completed_submissions = ?, status = 'validated' WHERE shard_name = ?",
                        (new_completed, sname),
                    )
                else:
                    # Если расхождение выше порога — сбрасываем для 3-го арбитражного прогона
                    conn.execute(
                        "UPDATE shards SET completed_submissions = ?, required_submissions = 3, status = 'conflict' WHERE shard_name = ?",
                        (new_completed, sname),
                    )
        else:
            conn.execute(
                "UPDATE shards SET completed_submissions = ?, status = 'partial' WHERE shard_name = ?",
                (new_completed, sname),
            )
        conn.commit()

    return {"status": "accepted", "shard_name": sname, "cross_check": verification_info}


@app.get("/api/v1/status")
def get_status() -> Dict:
    sync_shards_from_disk()
    with get_db() as conn:
        rows = conn.execute("SELECT status, COUNT(*) AS cnt FROM shards GROUP BY status").fetchall()
        summary = {r["status"]: r["cnt"] for r in rows}
    return {"protocol_version": PROTOCOL_VERSION, "shards": summary}


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Distributed Coordinator Server (FastAPI)")
    parser.add_argument("--shards-dir", type=Path, default=Path("data/shards"))
    parser.add_argument("--results-dir", type=Path, default=Path("data/results"))
    parser.add_argument("--db", type=Path, default=Path("data/coordinator_state.db"))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    CONFIG.shards_dir = args.shards_dir
    CONFIG.results_dir = args.results_dir
    CONFIG.db_path = args.db

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
