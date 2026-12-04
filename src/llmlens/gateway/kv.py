"""Key-value + vector storage behind caches and limits: in-memory (dev/tests) and Redis Stack."""
from __future__ import annotations

import time
import uuid
from typing import Any, Protocol

import numpy as np


class KV(Protocol):
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None: ...
    async def incrby(self, key: str, amount: float, ttl_s: int | None = None) -> float: ...
    async def take(self, key: str, capacity: float, per_s: float, n: float = 1) -> bool: ...


class VectorIndex(Protocol):
    async def search(self, ns: str, vec: np.ndarray) -> tuple[float, str, str] | None: ...
    async def add(self, ns: str, vec: np.ndarray, value: str, label: str, ttl_s: int) -> None: ...
    async def clear(self, ns: str) -> int: ...


class MemoryKV:
    def __init__(self) -> None:
        self.d: dict[str, tuple[str, float | None]] = {}
        self.buckets: dict[str, tuple[float, float]] = {}

    async def get(self, key: str) -> str | None:
        v = self.d.get(key)
        if v is None or (v[1] is not None and v[1] < time.time()):
            self.d.pop(key, None)
            return None
        return v[0]

    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None:
        self.d[key] = (value, time.time() + ttl_s if ttl_s else None)

    async def incrby(self, key: str, amount: float, ttl_s: int | None = None) -> float:
        total = float(await self.get(key) or 0) + amount
        old = self.d.get(key)
        self.d[key] = (repr(total), old[1] if old else (time.time() + ttl_s if ttl_s else None))
        return total

    async def take(self, key: str, capacity: float, per_s: float, n: float = 1) -> bool:
        now = time.monotonic()
        tokens, last = self.buckets.get(key, (capacity, now))
        tokens = min(capacity, tokens + (now - last) * per_s)
        ok = tokens >= n
        self.buckets[key] = (tokens - n if ok else tokens, now)
        return ok


_BUCKET_LUA = """
local t = redis.call('HMGET', KEYS[1], 'tokens', 'ts')
local cap, rate, n, now = tonumber(ARGV[1]), tonumber(ARGV[2]), tonumber(ARGV[3]), tonumber(ARGV[4])
local tokens = tonumber(t[1]) or cap
local ts = tonumber(t[2]) or now
tokens = math.min(cap, tokens + math.max(0, now - ts) * rate)
local ok = 0
if tokens >= n then tokens = tokens - n; ok = 1 end
redis.call('HSET', KEYS[1], 'tokens', tostring(tokens), 'ts', tostring(now))
redis.call('EXPIRE', KEYS[1], 3600)
return ok
"""


class RedisKV:
    def __init__(self, client: Any):
        self.r = client

    async def get(self, key: str) -> str | None:
        v = await self.r.get(key)
        return v.decode() if isinstance(v, bytes) else v

    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None:
        await self.r.set(key, value, ex=ttl_s)

    async def incrby(self, key: str, amount: float, ttl_s: int | None = None) -> float:
        total = float(await self.r.incrbyfloat(key, amount))
        if ttl_s and await self.r.ttl(key) < 0:
            await self.r.expire(key, ttl_s)
        return total

    async def take(self, key: str, capacity: float, per_s: float, n: float = 1) -> bool:
        return bool(await self.r.eval(_BUCKET_LUA, 1, key, capacity, per_s, n, time.time()))


class MemoryVectorIndex:
    """Exact cosine search per namespace (vectors are L2-normalised)."""

    def __init__(self, max_entries: int = 20000):
        self.ns: dict[str, list[tuple[np.ndarray, str, str, float]]] = {}
        self.max_entries = max_entries

    async def search(self, ns: str, vec: np.ndarray) -> tuple[float, str, str] | None:
        now = time.time()
        items = [x for x in self.ns.get(ns, []) if x[3] > now]
        if not items:
            return None
        self.ns[ns] = items
        sims = np.stack([x[0] for x in items]) @ vec
        i = int(np.argmax(sims))
        return float(sims[i]), items[i][1], items[i][2]

    async def add(self, ns: str, vec: np.ndarray, value: str, label: str, ttl_s: int) -> None:
        items = self.ns.setdefault(ns, [])
        items.append((vec, value, label, time.time() + ttl_s))
        del items[: max(0, len(items) - self.max_entries)]

    async def clear(self, ns: str) -> int:
        return len(self.ns.pop(ns, []))


def _s(x: Any) -> str:
    return x.decode() if isinstance(x, bytes) else str(x)


def search_rows(res: Any) -> list[tuple[str, dict[str, str]]]:
    """FT.SEARCH reply as (key, fields), for both reply formats.

    RESP2: [total, key, [f, v, ...], key, ...] (no field lists with NOCONTENT).
    RESP3 (newer clients and servers): {"total_results": n, "results": [{"id": key, "extra_attributes": {f: v}}]}.
    """
    if isinstance(res, dict):
        m = {_s(k): v for k, v in res.items()}
        out = []
        for row in m.get("results") or []:
            r = {_s(k): v for k, v in row.items()}
            attrs = r.get("extra_attributes") or {}
            out.append((_s(r["id"]), {_s(k): _s(v) for k, v in attrs.items()}))
        return out
    if not res or int(res[0]) == 0:
        return []
    items, out, i = list(res[1:]), [], 0
    while i < len(items):
        key, fields = _s(items[i]), {}
        if i + 1 < len(items) and isinstance(items[i + 1], (list, tuple)):
            f = items[i + 1]
            fields = {_s(f[j]): _s(f[j + 1]) for j in range(0, len(f), 2)}
            i += 1
        out.append((key, fields))
        i += 1
    return out


class RedisVectorIndex:
    """RediSearch HNSW index, namespaced by a TAG field. Requires Redis Stack."""

    def __init__(self, client: Any, dim: int, name: str = "llmlens:sem"):
        self.r, self.dim, self.name, self.ready = client, dim, name, False

    async def _ensure(self) -> None:
        if self.ready:
            return
        try:
            await self.r.execute_command(
                "FT.CREATE", self.name, "ON", "HASH", "PREFIX", "1", self.name + ":", "SCHEMA", "ns", "TAG",
                "vec", "VECTOR", "HNSW", "6", "TYPE", "FLOAT32", "DIM", self.dim, "DISTANCE_METRIC", "COSINE")
        except Exception as e:
            if "exists" not in str(e).lower():
                raise
        self.ready = True

    async def search(self, ns: str, vec: np.ndarray) -> tuple[float, str, str] | None:
        await self._ensure()
        res = await self.r.execute_command(
            "FT.SEARCH", self.name, f"(@ns:{{{ns}}})=>[KNN 1 @vec $v AS dist]", "PARAMS", "2", "v",
            vec.astype(np.float32).tobytes(), "RETURN", "3", "dist", "value", "label", "DIALECT", "2")
        rows = search_rows(res)
        if not rows:
            return None
        d = rows[0][1]
        return 1.0 - float(d["dist"]), d["value"], d["label"]

    async def add(self, ns: str, vec: np.ndarray, value: str, label: str, ttl_s: int) -> None:
        await self._ensure()
        key = f"{self.name}:{uuid.uuid4().hex}"
        await self.r.hset(key, mapping={"ns": ns, "vec": vec.astype(np.float32).tobytes(), "value": value, "label": label})
        await self.r.expire(key, ttl_s)

    async def clear(self, ns: str) -> int:
        await self._ensure()
        n = 0
        while keys := [k for k, _ in search_rows(await self.r.execute_command(
                "FT.SEARCH", self.name, f"@ns:{{{ns}}}", "NOCONTENT", "LIMIT", "0", "500"))]:
            n += int(await self.r.delete(*keys))
        return n


def make_stores(redis_url: str, dim: int) -> tuple[KV, VectorIndex]:
    if redis_url.startswith("memory"):
        return MemoryKV(), MemoryVectorIndex()
    import redis.asyncio as aioredis

    client = aioredis.from_url(redis_url, socket_timeout=1.0, socket_connect_timeout=1.0)
    return RedisKV(client), RedisVectorIndex(client, dim)
