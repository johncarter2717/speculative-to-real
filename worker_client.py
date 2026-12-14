#!/usr/bin/env python3
"""
worker_client.py — Сетевой цикл распределённого клиента (Distributed Citizen Science, v1.4.1).

Автоматизирует полный цикл участия добровольца с локальным GPU:
1. Запрашивает свободный шард у сервера-координатора (`POST /api/v1/lease`).
2. Скачивает `shard_XXXX.parquet` (`GET /api/v1/shards/{name}`) и сверяет контрольную сумму SHA-256.
3. Вызывает локальный пайплайн экстракции и векторизации (`worker_v14.py`).
4. Отправляет готовый `result_XXXX.parquet` обратно на координатор (`POST /api/v1/submit`)
   и переходит к следующему шарду до исчерпания очереди.
"""

import argparse
import hashlib
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

WORKER_VERSION = "1.4.1"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_worker_loop(
    server_url: str,
    worker_id: str,
    work_dir: Path,
    worker_script: Path,
    grammar_path: Path,
    llm_url: str,
    tei_url: str,
    max_shards: int = 0,
    poll_interval: int = 30,
) -> None:
    server = server_url.rstrip("/")
    work_dir.mkdir(parents=True, exist_ok=True)
    processed = 0

    print(f"[START] Worker '{worker_id}' (v{WORKER_VERSION}) connected to {server}")

    while True:
        if max_shards and processed >= max_shards:
            print(f"[DONE] Reached --max-shards={max_shards}. Exiting.")
            break

        try:
            lease_resp = requests.post(
                f"{server}/api/v1/lease",
                json={"worker_id": worker_id, "worker_version": WORKER_VERSION},
                timeout=30,
            )
            lease_resp.raise_for_status()
            lease = lease_resp.json()
        except Exception as exc:
            print(f"[WARN] Failed to contact coordinator ({exc}). Retrying in {poll_interval}s...")
            time.sleep(poll_interval)
            continue

        if lease.get("status") != "assigned":
            print(f"[IDLE] Queue empty ({lease.get('message', 'no shards')}). Sleeping {poll_interval}s...")
            time.sleep(poll_interval)
            continue

        lease_id = lease["lease_id"]
        shard_name = lease["shard_name"]
        expected_sha = lease["sha256"]
        download_url = f"{server}{lease['download_url']}"

        local_shard = work_dir / shard_name
        local_result = work_dir / shard_name.replace("shard_", "result_")

        try:
            print(f"[LEASE] Assigned {shard_name} (lease_id={lease_id})")
            with requests.get(download_url, stream=True, timeout=120) as dl:
                dl.raise_for_status()
                with local_shard.open("wb") as f:
                    for chunk in dl.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)

            actual_sha = compute_sha256(local_shard)
            if actual_sha != expected_sha:
                raise RuntimeError(f"SHA-256 mismatch for {shard_name}: expected {expected_sha}, got {actual_sha}")

            cmd = [
                sys.executable,
                str(worker_script),
                "--shard", str(local_shard),
                "--output", str(local_result),
                "--grammar", str(grammar_path),
                "--llm-url", llm_url,
                "--tei-url", tei_url,
            ]
            subprocess.run(cmd, check=True)

            with local_result.open("rb") as res_f:
                sub_resp = requests.post(
                    f"{server}/api/v1/submit",
                    data={
                        "lease_id": lease_id,
                        "worker_id": worker_id,
                        "worker_version": WORKER_VERSION,
                    },
                    files={"file": (local_result.name, res_f, "application/octet-stream")},
                    timeout=180,
                )
                sub_resp.raise_for_status()
                sub_info = sub_resp.json()

            processed += 1
            print(f"[SUBMITTED] {shard_name} accepted (#{processed}). Cross-check: {sub_info.get('cross_check')}")

        except Exception as exc:
            print(f"[ERROR] Processing {shard_name} failed: {exc}. Waiting {poll_interval}s...")
            time.sleep(poll_interval)
        finally:
            local_shard.unlink(missing_ok=True)
            local_result.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Distributed Citizen Science Worker Client (v1.4.1)")
    parser.add_argument("--server", type=str, default="http://127.0.0.1:8000", help="URL сервера-координатора")
    parser.add_argument("--worker-id", type=str, default=socket.gethostname(), help="Уникальный ID узла")
    parser.add_argument("--work-dir", type=Path, default=Path(".worker_tmp"), help="Временная папка для шардов")
    parser.add_argument("--worker-script", type=Path, default=Path("pipelines/worker_v14.py"))
    parser.add_argument("--grammar", type=Path, default=Path("schemas/extraction_v14.gbnf"))
    parser.add_argument("--llm-url", type=str, default="http://127.0.0.1:8080/v1/chat/completions")
    parser.add_argument("--tei-url", type=str, default="http://127.0.0.1:8081/embed")
    parser.add_argument("--max-shards", type=int, default=0, help="Остановиться после N шардов (0 = бесконечно)")
    parser.add_argument("--poll-interval", type=int, default=30, help="Пауза опроса пустой очереди (сек)")
    args = parser.parse_args()

    run_worker_loop(
        server_url=args.server,
        worker_id=args.worker_id,
        work_dir=args.work_dir,
        worker_script=args.worker_script,
        grammar_path=args.grammar,
        llm_url=args.llm_url,
        tei_url=args.tei_url,
        max_shards=args.max_shards,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    main()
