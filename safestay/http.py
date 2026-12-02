"""Disk-backed JSON HTTP client shared by the task modules."""

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import monotonic, sleep, time

import requests
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
_service_locks: dict[str, Lock] = {}
_service_times: dict[str, float] = {}
_registry_lock = Lock()


class ServiceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ApiResponse:
    data: object
    retrieved_at: str
    cached: bool
    stale: bool = False


class HttpCache:
    def __init__(self, directory=None, *, offline=False):
        self.directory = Path(directory or os.getenv("SAFESTAY_CACHE_DIR") or ROOT / "cache")
        self.offline = offline
        self.live_calls = 0
        self.cache_hits = 0

    def request(self, service, url, *, method="GET", params=None, body=None,
                headers=None, refresh=False, fallback=True, validate=None,
                required_env=(), timeout=(5, 60), rate_limit_retries=0, failure_cooldown=0,
                query_auth=None):
        """Keep auth out of the cache key. Use query_auth only when a provider requires it."""
        key = json.dumps([service, method, url, params, body], sort_keys=True)
        path = self.directory / (hashlib.sha256(key.encode()).hexdigest() + ".json")
        cooldown = path.with_suffix(".cooldown")

        def read():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                if record["ok"] and (validate is None or validate(record["data"])):
                    return record
            except (OSError, ValueError, KeyError, TypeError):
                pass
            return None

        def replay(record, *, stale=False):
            self.cache_hits += 1
            return ApiResponse(record["data"], record["retrieved_at"], True, stale)

        # Cache files are replaced atomically. Readers can see a complete response
        # while a live request to the same service is still running.
        if not refresh or self.offline:
            saved = read()
            if saved is not None:
                return replay(saved)
        if self.offline:
            raise ServiceError(f"No cached response for {service}.")

        with _registry_lock:
            lock = _service_locks.setdefault(service, Lock())
        with lock:
            saved = read()
            if saved is not None and not refresh:
                return replay(saved)
            if failure_cooldown and not refresh:
                try:
                    recently_failed = time() - cooldown.stat().st_mtime < failure_cooldown
                except FileNotFoundError:
                    recently_failed = False
                if recently_failed:
                    raise ServiceError(f"{service} recently failed to return these rates.")
            missing = [name for name in required_env if not os.getenv(name)]
            if missing:
                raise ServiceError(f"Set {', '.join(missing)} to call {service}.")
            failure = f"{service} did not return a usable response."
            for attempt in range(rate_limit_retries + 1):
                previous = _service_times.get(service)
                if previous is not None:
                    sleep(max(0, 1 - (monotonic() - previous)))
                self.live_calls += 1
                try:
                    request_params = {**(params or {}), **query_auth} if query_auth else params
                    response = requests.request(method, url, params=request_params, json=body,
                                                headers=headers, timeout=timeout)
                    now = datetime.now(timezone.utc).isoformat()
                    try:
                        data = response.json()
                    except ValueError:
                        data = response.text
                    if query_auth:
                        sanitized = json.dumps(data)
                        for secret in filter(None, query_auth.values()):
                            sanitized = sanitized.replace(secret, "[redacted]")
                        data = json.loads(sanitized)
                    ok = response.ok and (validate(data) if validate else not isinstance(data, str))
                    entry = {"service": service, "retrieved_at": now,
                             "status": response.status_code, "ok": ok, "data": data}
                    if ok:
                        self._write(path, entry)
                        cooldown.unlink(missing_ok=True)
                        return ApiResponse(data, now, False)
                    failure_path = path.with_name(f"{path.stem}.error-{now.replace(':', '')}.json")
                    self._write(failure_path, entry)
                    if response.status_code == 429:
                        failure = f"The {service} service is at its rate limit. Try again shortly."
                    elif response.status_code in (401, 403):
                        failure = f"The {service} service rejected the configured access."
                except (requests.ConnectionError, requests.Timeout):
                    failure = f"The {service} service did not respond in time."
                    if attempt == rate_limit_retries:
                        break
                    continue
                except requests.RequestException:
                    break
                finally:
                    _service_times[service] = monotonic()
                if response.status_code != 429 or attempt == rate_limit_retries:
                    break
                retry = response.headers.get("Retry-After", "")
                match = re.search(r"try again in ([0-9.]+)s", response.text, re.IGNORECASE)
                delay = float(retry) if re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", retry) else (
                    float(match.group(1)) if match else 20
                )
                if delay > 65:
                    break
                sleep(max(1, delay + 1))
            if failure_cooldown:
                cooldown.parent.mkdir(parents=True, exist_ok=True)
                cooldown.touch()
            if fallback and saved is not None:
                return replay(saved, stale=True)
            raise ServiceError(failure)

    @staticmethod
    def _write(path, entry):
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
            temporary = Path(file.name)
            try:
                json.dump(entry, file, ensure_ascii=False)
                file.close()
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
