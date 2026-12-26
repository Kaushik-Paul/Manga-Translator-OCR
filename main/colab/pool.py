"""
Shared Colab GPU Pool client (v2 — HF Space-to-Space contract).

Allows unconnected HF Spaces (`translator` and `colorizer`) to share one
Google Colab GPU VM autonomously without any laptop daemon:
- Headless OAuth via `COLAB_OAUTH_TOKEN_JSON` (in-memory only, no OS keyring).
- VM discovery via `client.list_assignments()` before `client.assign()`.
- Manual-notebook safety via `/content/pool/managed.json` (never hijacks or
  unassigns an unmanaged browser VM).
- Safe idle shutdown via non-blocking `/content/pool/gpu.lock` + live lease
  check + `state.json.stopping = true` before `client.unassign(endpoint)`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import tarfile
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from ..gcp_storage import get_bucket

logger = logging.getLogger(__name__)

POOL_DIR = "/content/pool"
MANAGED_PATH = f"{POOL_DIR}/managed.json"
LOCK_PATH = f"{POOL_DIR}/gpu.lock"
LEASES_DIR = f"{POOL_DIR}/leases"
STATE_PATH = f"{POOL_DIR}/state.json"

REFUSED_BLOB_PATH = "colab-pool/refused.json"
COLAB_BROWSER_URL = "https://colab.research.google.com"

PROJECT_NAME = "translator"
PROJECT_DIR = f"/content/{PROJECT_NAME}"
LEASE_TTL_SECONDS = 180

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_RUNTIME_PREFIX = "colab-queue/runtime"
# Large unused CJK fonts are excluded so the code bundle stays ~150 KB.
_SKIP_FONTS = {
    "NotoSansCJK-Bold.ttc",
    "wqy-zenhei.ttc",
    "DroidSansFallbackFull.ttf",
}

_JSON_SENTINEL = "__POOL_JSON__:"
_HTTP_STATUS_RE = re.compile(r"\b(401|403|412|429|500|502|503|504)\b")
_REFUSAL_REASON_MAX_LEN = 500


class ManualVMInUseError(RuntimeError):
    """An unmanaged (browser) Colab GPU runtime is currently active."""


class ColabRefusedError(RuntimeError):
    """Colab allocation was refused or is locked by `colab-pool/refused.json`."""

    def __init__(self, message: str, record: dict | None = None) -> None:
        super().__init__(message)
        self.record: dict = dict(record) if isinstance(record, dict) else {}


def format_refusal_message(record: dict | None) -> str:
    """Format a human-readable summary of a `colab-pool/refused.json` record."""
    data = record if isinstance(record, dict) else {}
    source = data.get("source") or "unknown"
    timestamp = data.get("timestamp") or "unknown time"
    status_code = data.get("status_code")
    reason = data.get("reason") or "Colab allocation refused"
    status_part = f"HTTP {status_code} — " if status_code is not None else ""
    return (
        f"Colab is locked ({REFUSED_BLOB_PATH} set by '{source}' at {timestamp}: "
        f"{status_part}{reason}). Check {COLAB_BROWSER_URL} in your browser before resetting."
    )


def extract_refusal_details(exc_or_text: Exception | str) -> tuple[int | None, str]:
    """Extract `(status_code, reason)` from a Colab allocation exception or CLI output."""
    status_code: int | None = None
    parts: list[str] = []

    if isinstance(exc_or_text, Exception):
        resp = getattr(exc_or_text, "response", None)
        if resp is not None and getattr(resp, "status_code", None) is not None:
            try:
                status_code = int(resp.status_code)
            except (TypeError, ValueError):
                status_code = None
        if status_code is None and getattr(exc_or_text, "status_code", None) is not None:
            try:
                status_code = int(exc_or_text.status_code)  # type: ignore[attr-defined]
            except (TypeError, ValueError):
                status_code = None

        msg = str(exc_or_text).strip()
        if msg:
            parts.append(msg)
        body = getattr(exc_or_text, "response_body", None)
        if isinstance(body, str):
            body_clean = " ".join(body.split())
            if body_clean and body_clean not in msg:
                parts.append(body_clean)
    else:
        text = " ".join(str(exc_or_text).split())
        if text:
            parts.append(text)

    combined = " | ".join(parts).strip() or "Colab allocation refused"
    if status_code is None:
        match = _HTTP_STATUS_RE.search(combined)
        if match:
            status_code = int(match.group(1))

    return status_code, combined[:_REFUSAL_REASON_MAX_LEN]


def get_colab_refusal() -> dict | None:
    """Return the parsed `colab-pool/refused.json` record, or `None` if absent."""
    from google.api_core.exceptions import NotFound

    blob = get_bucket().blob(REFUSED_BLOB_PATH)
    try:
        raw = blob.download_as_text(encoding="utf-8")
    except NotFound:
        return None

    try:
        data = json.loads(raw)
        if isinstance(data, dict):
            return data
        return {
            "timestamp": "",
            "source": "unknown",
            "status_code": None,
            "reason": str(data)[:_REFUSAL_REASON_MAX_LEN],
        }
    except Exception:
        # Fail closed: if the lock file exists but is unreadable, keep Colab paused.
        return {
            "timestamp": "",
            "source": "unknown",
            "status_code": None,
            "reason": (raw or "Unreadable colab-pool/refused.json")[:_REFUSAL_REASON_MAX_LEN],
        }


def record_colab_refusal(
    reason: str,
    status_code: int | None = None,
    source: str = PROJECT_NAME,
) -> dict:
    """Write `colab-pool/refused.json` in GCS to halt all Colab allocations."""
    payload = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source,
        "status_code": status_code,
        "reason": (reason or "Colab allocation refused").strip()[:_REFUSAL_REASON_MAX_LEN],
    }
    get_bucket().blob(REFUSED_BLOB_PATH).upload_from_string(
        json.dumps(payload, indent=2),
        content_type="application/json",
    )
    logger.error(
        "Tripped shared Colab circuit breaker (%s): %s",
        REFUSED_BLOB_PATH,
        format_refusal_message(payload),
    )
    return payload


def clear_colab_refusal() -> bool:
    """Delete `colab-pool/refused.json` from GCS. Returns True if a lock was cleared."""
    from google.api_core.exceptions import NotFound

    try:
        get_bucket().blob(REFUSED_BLOB_PATH).delete()
    except NotFound:
        return False
    logger.info("Cleared shared Colab circuit breaker (%s).", REFUSED_BLOB_PATH)
    return True


def check_colab_refusal() -> None:
    """Raise `ColabRefusedError` if `colab-pool/refused.json` exists in GCS."""
    record = get_colab_refusal()
    if record is not None:
        raise ColabRefusedError(format_refusal_message(record), record=record)


@dataclass
class ManagedVM:
    """Handle to a verified pool-managed Colab GPU VM."""

    endpoint: str
    runtime: object  # colab_cli.runtime.ColabRuntime
    created: bool = False

    def close(self) -> None:
        try:
            self.runtime.stop(shutdown_kernel=False)
        except Exception as e:
            logger.debug("Ignoring runtime.stop error: %s", e)


def has_colab_oauth_token() -> bool:
    return bool(os.getenv("COLAB_OAUTH_TOKEN_JSON", "").strip())


def current_space_id() -> str:
    return (
        os.getenv("SPACE_ID", "").strip()
        or os.getenv("SPACE_HOST", "").strip()
        or socket.gethostname()
    )


def build_colab_client():
    """Create a headless `colab_cli.client.Client` from `COLAB_OAUTH_TOKEN_JSON`."""
    raw = os.getenv("COLAB_OAUTH_TOKEN_JSON", "").strip()
    if not raw:
        raise ValueError("COLAB_OAUTH_TOKEN_JSON is not set.")

    # Never allow colab-cli to silently retry failed /tun/m/assign calls.
    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"

    from colab_cli.client import Client, Prod
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2.credentials import Credentials

    info = json.loads(raw)
    creds = Credentials.from_authorized_user_info(info)
    session = AuthorizedSession(creds)
    return Client(Prod(), session)


def _extract_error(outputs: list[dict]) -> str | None:
    for item in outputs:
        if item.get("output_type") == "error":
            ename = item.get("ename", "Error")
            evalue = item.get("evalue", "")
            return f"{ename}: {evalue}".strip(": ")
    return None


def exec_json(runtime, code: str, timeout: float = 60.0) -> dict:
    """Execute `code` on a Colab kernel and parse its `_JSON_SENTINEL` stdout line."""
    outputs = runtime.execute_code(code, timeout=timeout)
    err = _extract_error(outputs)
    if err:
        raise RuntimeError(f"Colab pool helper failed: {err}")

    for item in outputs:
        if item.get("output_type") != "stream":
            continue
        text = item.get("text", "")
        if isinstance(text, list):
            text = "".join(text)
        for line in text.splitlines():
            if line.startswith(_JSON_SENTINEL):
                return json.loads(line[len(_JSON_SENTINEL) :])
    raise RuntimeError("Colab pool helper did not emit a JSON payload.")


def _find_gpu_assignment(client):
    from colab_cli.client import AssignmentVariant

    for item in client.list_assignments():
        if item.variant == AssignmentVariant.GPU:
            return item
    return None


def _inspect_vm_pool_state(runtime) -> dict:
    code = f"""
import json, os
managed = os.path.exists({MANAGED_PATH!r})
stopping = False
if os.path.exists({STATE_PATH!r}):
    try:
        with open({STATE_PATH!r}, "r", encoding="utf-8") as fh:
            stopping = bool(json.load(fh).get("stopping", False))
    except Exception:
        pass
print({ _JSON_SENTINEL!r } + json.dumps({{"managed": managed, "stopping": stopping}}), flush=True)
"""
    return exec_json(runtime, code, timeout=30.0)


def _write_managed_marker(runtime) -> None:
    code = f"""
import json, os, time
os.makedirs({LEASES_DIR!r}, exist_ok=True)
os.makedirs({PROJECT_DIR!r}, exist_ok=True)
tmp = {MANAGED_PATH!r} + ".tmp"
payload = {{
    "managed_by": "manga-colab-pool",
    "created_by": {PROJECT_NAME!r},
    "created_at": time.time(),
}}
with open(tmp, "w", encoding="utf-8") as fh:
    json.dump(payload, fh)
os.replace(tmp, {MANAGED_PATH!r})
print({ _JSON_SENTINEL!r } + json.dumps({{"ok": True}}), flush=True)
"""
    exec_json(runtime, code, timeout=30.0)


def _attach_existing_vm(existing) -> ManagedVM:
    """Verify `/content/pool/managed.json` on an active GPU VM and attach to it."""
    from colab_cli.runtime import ColabRuntime

    rt = ColabRuntime(
        url=existing.runtime_proxy_info.url,
        token=existing.runtime_proxy_info.token,
    )
    try:
        info = _inspect_vm_pool_state(rt)
        if not info.get("managed"):
            logger.info(
                "GPU VM %s missing managed.json; rechecking in 10s...",
                existing.endpoint,
            )
            time.sleep(10)
            info = _inspect_vm_pool_state(rt)
        if not info.get("managed"):
            rt.stop(shutdown_kernel=False)
            raise ManualVMInUseError(
                f"Active Colab GPU VM {existing.endpoint} is unmanaged (manual notebook)."
            )
        if info.get("stopping"):
            rt.stop(shutdown_kernel=False)
            raise RuntimeError(
                f"Managed Colab GPU VM {existing.endpoint} is shutting down."
            )
        logger.info("Attached to shared managed Colab GPU VM %s.", existing.endpoint)
        return ManagedVM(endpoint=existing.endpoint, runtime=rt, created=False)
    except ManualVMInUseError:
        raise
    except Exception:
        rt.stop(shutdown_kernel=False)
        raise


def _recheck_after_412(client) -> ManagedVM:
    """Handle HTTP 412 strictly read-only: wait 5s and call `list_assignments()` ONCE."""
    logger.info(
        "HTTP 412 cold-start race; waiting 5s for a single read-only discovery recheck..."
    )
    time.sleep(5)
    existing = _find_gpu_assignment(client)
    if existing is not None:
        return _attach_existing_vm(existing)
    raise RuntimeError(
        "Colab returned HTTP 412 (too many assignments), and no active GPU VM "
        "was found on single read-only recheck."
    )


def discover_or_provision_vm(
    client, gpu: str = "T4", high_mem: bool = True
) -> ManagedVM:
    """
    Step 1 of the v2 shared pool contract (hardened against allocation abuse):
    - Fail immediately with `ColabRefusedError` if `colab-pool/refused.json` exists.
    - Force `COLAB_CLI_ASSIGN_RETRIES=0` so `colab_cli.client.Client` never retries.
    - Check `list_assignments()` first and attach if a managed GPU VM exists.
    - Otherwise call `client.assign()` AT MOST ONCE with the configured shape (no
      retry loop, no `high_mem` fallback).
    - On HTTP 412 (`TooManyAssignmentsError`), wait 5s and call `list_assignments()`
      ONCE (strictly read-only, never a second `assign()`).
    - On any other allocation failure (503, 403, `outcome: 5`, `DENYLISTED`, etc.),
      immediately write `colab-pool/refused.json` and raise `ColabRefusedError`.
    """
    from colab_cli.client import (
        Accelerator,
        TooManyAssignmentsError,
        Variant,
        resolve_assign_shape,
    )
    from colab_cli.runtime import ColabRuntime

    os.environ["COLAB_CLI_ASSIGN_RETRIES"] = "0"
    check_colab_refusal()

    accel = Accelerator(gpu.strip().upper() or "T4")
    shape = resolve_assign_shape(accel, high_mem=high_mem)

    existing = _find_gpu_assignment(client)
    if existing is not None:
        return _attach_existing_vm(existing)

    logger.info(
        "No active Colab GPU VM found; allocating %s (high_mem=%s) once...",
        accel.value,
        high_mem,
    )
    try:
        assigned = client.assign(
            uuid.uuid4(),
            variant=Variant.GPU,
            accelerator=accel,
            shape=shape,
        )
    except TooManyAssignmentsError:
        return _recheck_after_412(client)
    except ColabRefusedError:
        raise
    except Exception as e:
        status_code, reason = extract_refusal_details(e)
        if status_code == 412 and "DENYLISTED" not in reason.upper():
            return _recheck_after_412(client)
        record = record_colab_refusal(reason=reason, status_code=status_code)
        raise ColabRefusedError(format_refusal_message(record), record=record) from e

    proxy = getattr(assigned, "runtime_proxy_info", None)
    outcome = getattr(assigned, "outcome", None)
    if proxy is None or outcome == 5 or "DENYLISTED" in repr(assigned).upper():
        status_code, reason = extract_refusal_details(
            f"Unexpected Colab assignment response (outcome={outcome}): {assigned!r}"
        )
        record = record_colab_refusal(reason=reason, status_code=status_code)
        raise ColabRefusedError(format_refusal_message(record), record=record)

    rt = ColabRuntime(url=proxy.url, token=proxy.token)
    try:
        _write_managed_marker(rt)
    except Exception:
        rt.stop(shutdown_kernel=False)
        raise
    logger.info("Provisioned shared managed Colab %s VM %s.", accel.value, assigned.endpoint)
    return ManagedVM(endpoint=assigned.endpoint, runtime=rt, created=True)


def try_idle_shutdown(client, idle_stop_seconds: int = 300) -> tuple[str, float]:
    """
    Step 4 of the v2 shared pool contract:
    Atomically verify `managed.json`, non-blocking `gpu.lock`, 0 live leases,
    and `now - state.last_used_at >= idle_stop_seconds` before calling
    `client.unassign(endpoint)`.

    Returns `(status, retry_after_seconds)` where status is one of:
    `"no_vm"`, `"unmanaged"`, `"busy"`, `"active_leases"`, `"cooling_down"`,
    `"stopped"`.
    """
    from colab_cli.runtime import ColabRuntime

    existing = _find_gpu_assignment(client)
    if existing is None:
        return "no_vm", 0.0

    rt = ColabRuntime(
        url=existing.runtime_proxy_info.url,
        token=existing.runtime_proxy_info.token,
    )
    check_code = f"""
import fcntl, glob, json, os, time

def emit(obj):
    print({ _JSON_SENTINEL!r } + json.dumps(obj), flush=True)

if not os.path.exists({MANAGED_PATH!r}):
    emit({{"status": "unmanaged", "retry_after": 0}})
else:
    os.makedirs({LEASES_DIR!r}, exist_ok=True)
    fd = os.open({LOCK_PATH!r}, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            emit({{"status": "busy", "retry_after": 60}})
        else:
            now = time.time()
            live = []
            for path in glob.glob(os.path.join({LEASES_DIR!r}, "*.json")):
                try:
                    with open(path, "r", encoding="utf-8") as fh:
                        data = json.load(fh)
                    updated = float(data.get("updated_at", 0))
                    ttl = float(data.get("ttl_sec", {LEASE_TTL_SECONDS}))
                    if now - updated > ttl:
                        os.unlink(path)
                    else:
                        live.append(data.get("project", os.path.basename(path)))
                except Exception:
                    try:
                        os.unlink(path)
                    except OSError:
                        pass
            if live:
                emit({{"status": "active_leases", "leases": live, "retry_after": 60}})
            else:
                state = {{}}
                if os.path.exists({STATE_PATH!r}):
                    try:
                        with open({STATE_PATH!r}, "r", encoding="utf-8") as fh:
                            state = json.load(fh)
                    except Exception:
                        state = {{}}
                last_used = float(state.get("last_used_at", 0))
                if last_used <= 0:
                    try:
                        with open({MANAGED_PATH!r}, "r", encoding="utf-8") as fh:
                            last_used = float(json.load(fh).get("created_at", now))
                    except Exception:
                        last_used = now
                idle_for = max(0.0, now - last_used)
                remaining = float({idle_stop_seconds}) - idle_for
                if remaining > 0:
                    emit({{"status": "cooling_down", "retry_after": max(5.0, remaining)}})
                else:
                    state["stopping"] = True
                    tmp = {STATE_PATH!r} + ".tmp"
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(state, fh)
                    os.replace(tmp, {STATE_PATH!r})
                    emit({{"status": "should_stop", "retry_after": 0}})
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)
"""
    try:
        res = exec_json(rt, check_code, timeout=30.0)
    finally:
        rt.stop(shutdown_kernel=False)

    status = str(res.get("status", "busy"))
    retry_after = float(res.get("retry_after", 60.0))
    if status == "should_stop":
        logger.info(
            "Managed Colab VM %s idle for >= %ds with 0 live leases; unassigning.",
            existing.endpoint,
            idle_stop_seconds,
        )
        client.unassign(existing.endpoint)
        return "stopped", 0.0
    logger.debug("Idle shutdown skipped for %s (%s).", existing.endpoint, status)
    return status, retry_after


def upload_code_bundle(bundle_id: str) -> str:
    """Tar `main/` (excluding pycache and large unused CJK fonts) and upload to GCS."""
    blob_name = f"{_RUNTIME_PREFIX}/{bundle_id}.tar.gz"
    with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tmp:
        tar_path = Path(tmp.name)
    try:
        with tarfile.open(tar_path, "w:gz") as tf:
            for path in (_PROJECT_ROOT / "main").rglob("*"):
                if "__pycache__" in path.parts or path.suffix == ".pyc":
                    continue
                if path.name in _SKIP_FONTS:
                    continue
                if path.is_file():
                    tf.add(path, arcname=str(path.relative_to(_PROJECT_ROOT)))
        get_bucket().blob(blob_name).upload_from_filename(str(tar_path))
        return blob_name
    finally:
        tar_path.unlink(missing_ok=True)
