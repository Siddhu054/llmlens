"""Gateway overhead and throughput against a real uvicorn server with the mock provider."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MOCK_MS = 50

SERVER = f"""
import os, uvicorn
from llmlens.gateway.app import build_pipeline, create_app
from llmlens.gateway.auth import AppRegistry
from llmlens.gateway.providers import MockProvider, MultiProvider
from llmlens.sdk.tracing import CallbackExporter, init_tracing
if os.environ["TRACING"] == "1":
    init_tracing("load", CallbackExporter(lambda s: None))
reg = AppRegistry()
for a in reg.apps.values(): a.rpm = 1e9; a.daily_budget_usd = a.monthly_budget_usd = None
app = create_app(build_pipeline(provider=MultiProvider(MockProvider(latency_ms={MOCK_MS}))), reg)
uvicorn.run(app, host="127.0.0.1", port=int(os.environ["PORT"]), log_level="error")
"""


async def drive(port: int, n: int, conc: int, unique: bool) -> dict[str, float]:
    lat: list[float] = []
    ov: list[float] = []
    it = iter(range(n))
    tag = time.time_ns()
    async with httpx.AsyncClient(timeout=30, limits=httpx.Limits(max_connections=conc)) as c:
        async def worker() -> None:
            for i in it:
                q = f"{tag} question number {i}" if unique else f"{tag} shared question"
                t = time.perf_counter()
                r = await c.post(f"http://127.0.0.1:{port}/v1/chat/completions", headers={"authorization": "Bearer dev-docsqa"},
                                 json={"model": "mock/strong", "temperature": 0 if not unique else 1, "messages": [{"role": "user", "content": q}]})
                r.raise_for_status()
                lat.append((time.perf_counter() - t) * 1000)
                ov.append(lat[-1] - (MOCK_MS if r.headers["x-llmlens-cache"] == "miss" else 0))
        t0 = time.perf_counter()
        await asyncio.gather(*(worker() for _ in range(conc)))
        dt = time.perf_counter() - t0
    return {"n": n, "concurrency": conc, "rps": n / dt, "overhead_p50_ms": float(np.percentile(ov, 50)), "overhead_p95_ms": float(np.percentile(ov, 95)), "latency_p95_ms": float(np.percentile(lat, 95))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-p95-ms", type=float)
    ap.add_argument("-n", type=int, default=400)
    a = ap.parse_args()
    out: dict[str, object] = {"mock_latency_ms": MOCK_MS, "note": "client and server on the same machine; overhead includes loopback HTTP and the client"}
    for tracing in ("0", "1"):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        env = {**os.environ, "PYTHONPATH": str(ROOT / "src"), "EMBEDDER": "hash", "REDIS_URL": "memory://", "TRACING": tracing, "PORT": str(port)}
        p = subprocess.Popen([sys.executable, "-c", SERVER], env=env, cwd=ROOT)
        try:
            for _ in range(240):
                try:
                    httpx.get(f"http://127.0.0.1:{port}/health", timeout=1)
                    break
                except httpx.HTTPError:
                    time.sleep(0.5)
            asyncio.run(drive(port, 50, 4, True))  # warm-up
            k = "tracing_on" if tracing == "1" else "tracing_off"
            out[k] = {"sequential": asyncio.run(drive(port, a.n, 1, True)), "concurrent": asyncio.run(drive(port, a.n * 3, 20, True)),
                      "cache_hits": asyncio.run(drive(port, a.n, 1, False))}
        finally:
            p.terminate()
            p.wait()
    print(json.dumps(out, indent=1))
    (ROOT / "bench/results").mkdir(parents=True, exist_ok=True)
    (ROOT / "bench/results/load.json").write_text(json.dumps(out, indent=1), encoding="utf-8", newline="\n")
    p95 = out["tracing_on"]["sequential"]["overhead_p95_ms"]  # type: ignore[index]
    if a.assert_p95_ms and p95 > a.assert_p95_ms:
        print(f"FAIL overhead p95 {p95:.1f} ms > {a.assert_p95_ms} ms")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
