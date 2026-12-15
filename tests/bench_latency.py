"""In-process proxy overhead with a fake upstream. Run: python -m tests.bench_latency"""
import statistics
import time

import httpx
from fastapi.testclient import TestClient

from marginrescue.proxy import gateway


def main():
    real = httpx.AsyncClient

    def fake(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(lambda r: httpx.Response(200, json={"id": "1"}))
        return real(*args, **kwargs)

    httpx.AsyncClient = fake
    payload = {"model": "gpt-6.2-astra", "messages": [{"role": "user", "content": "bench " * 200}]}
    latencies = []
    with TestClient(gateway.app) as client:
        for _ in range(200):
            start = time.perf_counter()
            client.post("/v1/chat/completions", json=payload)
            latencies.append((time.perf_counter() - start) * 1000.0)
    latencies.sort()
    print(f"n=200 p50={statistics.median(latencies):.2f}ms p95={latencies[190]:.2f}ms p99={latencies[198]:.2f}ms")


if __name__ == "__main__":
    main()
