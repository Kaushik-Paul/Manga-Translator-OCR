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
import socket
import time
import uuid
from dataclasses import dataclass

logger = logging.getLogger(__name__)

POOL_DIR = "/content/pool"
MANAGED_PATH = f"{POOL_DIR}/managed.json"
LOCK_PATH = f"{POOL_DIR}/gpu.lock"
LEASES_DIR = f"{POOL_DIR}/leases"
STATE_PATH = f"{POOL_DIR}/state.json"

PROJECT_NAME = "translator"
PROJECT_DIR = f"/content/{PROJECT_NAME}"
VENV_DIR = f"/content/venvs/{PROJECT_NAME}"
WORKER_PID_PATH = f"{PROJECT_DIR}/worker.pid"
LEASE_TTL_SECONDS = 180

_JSON_SENTINEL = "__POOL_JSON__:"


class ManualVMInUseError(RuntimeError):
    """An unmanaged (browser) Colab GPU runtime is currently active."""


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


def discover_or_provision_vm(
    client, gpu: str = "T4", high_mem: bool = True
) -> ManagedVM:
    """
    Step 1 of the v2 shared pool contract:
    - Always check `list_assignments()` first.
    - If a GPU VM exists, verify `/content/pool/managed.json` (with one 10s
      recheck). Raises `ManualVMInUseError` if unmanaged.
    - If none exists, allocate `gpu` (handling HTTP 412 race by retrying
      discovery) and write `/content/pool/managed.json`.
    """
    from colab_cli.client import (
        Accelerator,
        TooManyAssignmentsError,
        Variant,
        resolve_assign_shape,
    )
    from colab_cli.runtime import ColabRuntime

    accel = Accelerator(gpu.strip().upper() or "T4")
    shape = resolve_assign_shape(accel, high_mem=high_mem)

    for _attempt in range(5):
        existing = _find_gpu_assignment(client)
        if existing is not None:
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
                    logger.info(
                        "Managed VM %s is shutting down; waiting 10s before re-discovery.",
                        existing.endpoint,
                    )
                    rt.stop(shutdown_kernel=False)
                    time.sleep(10)
                    continue
                logger.info("Attached to shared managed Colab GPU VM %s.", existing.endpoint)
                return ManagedVM(endpoint=existing.endpoint, runtime=rt, created=False)
            except ManualVMInUseError:
                raise
            except Exception:
                rt.stop(shutdown_kernel=False)
                raise

        logger.info(
            "No active Colab GPU VM found; allocating %s (high_mem=%s)...",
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
            logger.info("HTTP 412 cold-start race; retrying discovery in 5s...")
            time.sleep(5)
            continue
        except Exception as e:
            if high_mem and shape != resolve_assign_shape(accel, high_mem=False):
                logger.warning(
                    "High-RAM %s allocation failed (%s); falling back to standard shape.",
                    accel.value,
                    e,
                )
                high_mem = False
                shape = resolve_assign_shape(accel, high_mem=False)
                continue
            raise

        proxy = assigned.runtime_proxy_info
        rt = ColabRuntime(url=proxy.url, token=proxy.token)
        try:
            _write_managed_marker(rt)
        except Exception:
            rt.stop(shutdown_kernel=False)
            raise
        logger.info("Provisioned shared managed Colab %s VM %s.", accel.value, assigned.endpoint)
        return ManagedVM(endpoint=assigned.endpoint, runtime=rt, created=True)

    raise RuntimeError("Could not discover or provision a managed Colab GPU VM after retries.")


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
