
"""Small Jenkins collector for authorized CI failure triage.

Uses only the Python standard library. Fetches the latest failed build per
configured job URL, then caches console text and metadata locally.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener


DEFAULT_CACHE = Path("data/raw")
DEFAULT_TIMEOUT_S = 15
DEFAULT_MAX_LOG_BYTES = 5_000_000


class JenkinsCollectionError(RuntimeError):
    """Raised when Jenkins data cannot be safely collected."""


def _validate_jenkins_url(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError("Invalid Jenkins URL")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Do not put credentials inside Jenkins URLs")
    return url.rstrip("/")


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(_validate_jenkins_url(url))
    if not parsed.hostname:
        raise ValueError("Invalid Jenkins URL")
    return (parsed.scheme.lower(), parsed.hostname.lower(), parsed.port or (443 if parsed.scheme == "https" else 80))


class _SameOriginRedirect(HTTPRedirectHandler):
    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        try:
            same_origin = _origin(req.full_url) == _origin(newurl)
        except ValueError:
            same_origin = False
        if not same_origin:
            raise JenkinsCollectionError("Jenkins redirect changes origin")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _headers() -> dict[str, str]:
    import base64

    headers = {"Accept": "application/json, text/plain"}
    user = os.getenv("JENKINS_USER")
    token = os.getenv("JENKINS_TOKEN")
    if user and token:
        encoded = base64.b64encode(f"{user}:{token}".encode()).decode()
        headers["Authorization"] = f"Basic {encoded}"
    return headers


def _get(url: str, timeout_s: int, max_bytes: int) -> bytes:
    request = Request(url, headers=_headers(), method="GET")
    try:
        with build_opener(_SameOriginRedirect()).open(request, timeout=timeout_s) as response:
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > max_bytes:
                raise JenkinsCollectionError(
                    f"Response exceeds {max_bytes} byte limit"
                )
            body = response.read(max_bytes + 1)
            if len(body) > max_bytes:
                raise JenkinsCollectionError(
                    f"Response exceeds {max_bytes} byte limit"
                )
            return body
    except HTTPError as exc:
        raise JenkinsCollectionError(
            f"Jenkins returned HTTP {exc.code}"
        ) from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise JenkinsCollectionError("Jenkins request failed") from exc


def _safe_filename(job_url: str, build_number: int) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", urlparse(job_url).path).strip("_")
    return f"{name or 'jenkins-job'}-build-{build_number}"

def collect_latest_failed_build(
    job_url: str,
    cache_dir: str | Path = DEFAULT_CACHE,
    *,
    timeout_s: int = DEFAULT_TIMEOUT_S,
    max_log_bytes: int = DEFAULT_MAX_LOG_BYTES,
    min_request_interval_s: float = 1.0,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Collect and cache the latest failed build for one Jenkins job.

    A local index avoids repeat network calls for an already cached job.
    Set force_refresh=True to check Jenkins for a newer failed build.
    """
    job_url = _validate_jenkins_url(job_url)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)

    # The index maps a job URL to the last successfully cached build.
    index_path = cache / "jenkins_cache_index.json"
    index: dict[str, Any] = {}

    if index_path.exists():
        try:
            loaded = json.loads(index_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                index = loaded
        except (OSError, json.JSONDecodeError):
            index = {}

    # Fast path: reuse the previously collected build without contacting Jenkins.
    if not force_refresh:
        entry = index.get(job_url)
        if isinstance(entry, dict):
            log_path = cache / str(entry.get("log_file", ""))
            meta_path = cache / str(entry.get("meta_file", ""))
            if (
                log_path.is_file()
                and meta_path.is_file()
                and log_path.parent.resolve() == cache.resolve()
                and meta_path.parent.resolve() == cache.resolve()
            ):
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    if (
                        meta.get("job_url") == job_url
                        and meta.get("build_number") == entry.get("build_number")
                    ):
                        return {
                            "status": "cached",
                            "cached": True,
                            "log_path": str(log_path),
                            "meta_path": str(meta_path),
                            "metadata": meta,
                        }
                except (OSError, json.JSONDecodeError):
                    pass

    api_url = (
        f"{job_url}/api/json"
        "?tree=name,url,lastFailedBuild[number,url,timestamp,result]"
    )
    api_data = json.loads(_get(api_url, timeout_s, 256_000).decode("utf-8"))
    failed = api_data.get("lastFailedBuild")

    if not failed or not isinstance(failed.get("number"), int):
        return {
            "job_url": job_url,
            "status": "no_failed_build",
            "cached": False,
        }

    build_number = failed["number"]
    base_name = _safe_filename(job_url, build_number)
    log_path = cache / f"{base_name}.log"
    meta_path = cache / f"{base_name}.meta.json"

    # The build may already exist even if the index was missing.
    if not force_refresh and log_path.is_file() and meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if (
                meta.get("job_url") == job_url
                and meta.get("build_number") == build_number
            ):
                index[job_url] = {
                    "build_number": build_number,
                    "log_file": log_path.name,
                    "meta_file": meta_path.name,
                }
                index_path.write_text(
                    json.dumps(index, indent=2),
                    encoding="utf-8",
                )
                return {
                    "status": "cached",
                    "cached": True,
                    "log_path": str(log_path),
                    "meta_path": str(meta_path),
                    "metadata": meta,
                }
        except (OSError, json.JSONDecodeError):
            pass

    time.sleep(max(0.0, min_request_interval_s))
    build_url = str(
        failed.get("url") or f"{job_url}/{build_number}/"
    ).rstrip("/")
    build_url = _validate_jenkins_url(build_url)
    if _origin(build_url) != _origin(job_url):
        raise JenkinsCollectionError("Jenkins build URL changes origin")
    console_url = f"{build_url}/consoleText"
    log_bytes = _get(console_url, timeout_s, max_log_bytes)
    log_text = log_bytes.decode("utf-8", errors="replace")

    metadata = {
        "job_name": str(api_data.get("name") or job_url),
        "job_url": job_url,
        "build_number": build_number,
        "build_url": build_url,
        "result": str(failed.get("result") or "FAILURE"),
        "timestamp": failed.get("timestamp"),
        "collected_at_epoch": int(time.time()),
        "log_file": log_path.name,
    }

    # Write files atomically so interrupted writes do not leave partial outputs.
    tmp_log = log_path.with_suffix(".log.tmp")
    tmp_meta = meta_path.with_suffix(".json.tmp")
    tmp_index = index_path.with_suffix(".json.tmp")

    tmp_log.write_text(log_text, encoding="utf-8")
    tmp_meta.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    tmp_log.replace(log_path)
    tmp_meta.replace(meta_path)

    index[job_url] = {
        "build_number": build_number,
        "log_file": log_path.name,
        "meta_file": meta_path.name,
    }
    tmp_index.write_text(json.dumps(index, indent=2), encoding="utf-8")
    tmp_index.replace(index_path)

    return {
        "status": "collected",
        "cached": False,
        "log_path": str(log_path),
        "meta_path": str(meta_path),
        "metadata": metadata,
    }



def collect_jobs(
    job_urls: list[str],
    cache_dir: str | Path = DEFAULT_CACHE,
) -> list[dict[str, Any]]:
    """Collect jobs independently so one failure does not hide other results."""
    results = []
    for job_url in job_urls:
        try:
            results.append(collect_latest_failed_build(job_url, cache_dir))
        except Exception as exc:
            results.append({
                "job_url": job_url,
                "status": "error",
                "error": str(exc),
                "cached": False,
            })
    return results
