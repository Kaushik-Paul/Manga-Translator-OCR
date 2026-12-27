"""
Shared-pool coordinator executed inside a Google Colab VM kernel.

Follows the v2 HF Space-to-Space Shared Colab GPU Harness Spec:
- Workspace: `/content/translator/`
- Per-project venv: `/content/venvs/translator` (`--system-site-packages`)
- GPU subprocess PID: `/content/translator/worker.pid` (never loads models in
  Jupyter kernel globals; killed on handoff so 100% of T4 VRAM is freed)
- Pool coordination under `/content/pool/`:
  - `leases/translator.json` (TTL 180s, refreshed in background while active)
  - `gpu.lock` (`fcntl.flock(LOCK_EX)` held only during active GPU turns)
  - `state.json` (`last_project`, `last_used_at`, `stopping`)

Can be launched either by `main/colab/space_dispatcher.py` (with base64 JSON
payload passed in `COLAB_WORKER_PAYLOAD_B64`) or by the legacy laptop
`main/colab/runner.py` (with `/content/worker.env`).
"""

from __future__ import annotations

import base64
import fcntl
import glob
import json
import os
import signal
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

_POOL_DIR = Path("/content/pool")
_LEASES_DIR = _POOL_DIR / "leases"
_LOCK_PATH = _POOL_DIR / "gpu.lock"
_STATE_PATH = _POOL_DIR / "state.json"

_PROJECT_NAME = "translator"
_PROJECT_DIR = Path("/content/translator")
_VENV_DIR = Path("/content/venvs/translator")
_WORKER_PID_PATH = _PROJECT_DIR / "worker.pid"
_LEASE_PATH = _LEASES_DIR / f"{_PROJECT_NAME}.json"
_LEASE_TTL_SECONDS = 180
_LEASE_REFRESH_SECONDS = 30
_LEGACY_ENV_FILE = Path("/content/worker.env")


class ColabJobFailedError(RuntimeError):
    """Raised when a translation job fails so the worker halts queue draining."""


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def _read_json(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _load_runtime_env() -> dict[str, str]:
    """Load worker env either from in-memory payload or legacy /content/worker.env."""
    env = dict(os.environ)
    b64_payload = env.pop("COLAB_WORKER_PAYLOAD_B64", "").strip()
    if b64_payload:
        loaded = json.loads(base64.b64decode(b64_payload).decode("utf-8"))
        for k, v in loaded.items():
            if v is not None:
                env[str(k)] = str(v)
    elif _LEGACY_ENV_FILE.exists():
        for line in _LEGACY_ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            env[k.strip()] = v.strip()

    env["MODEL_BACKEND"] = "local"
    env["TRANSLATION_BACKEND"] = "colab"
    if not env.get("HF_TOKEN"):
        env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    return env


def _sync_code_bundle(env: dict[str, str]) -> None:
    from google.cloud import storage
    from google.oauth2 import service_account

    bundle_blob = env.get("COLAB_BUNDLE_BLOB", "").strip()
    if not bundle_blob:
        raise RuntimeError("COLAB_BUNDLE_BLOB is not set.")

    _PROJECT_DIR.mkdir(parents=True, exist_ok=True)
    sa_info = json.loads(base64.b64decode(env["GCP_SERVICE_ACCOUNT_BASE64"]))
    creds = service_account.Credentials.from_service_account_info(sa_info)
    client = storage.Client(credentials=creds, project=creds.project_id)
    bucket_name = env.get("GCP_BUCKET_NAME", "").strip() or "manga-ocr-translation"
    bucket = client.bucket(bucket_name)

    tar_path = _PROJECT_DIR / "bundle.tar.gz"
    t0 = time.monotonic()
    bucket.blob(bundle_blob).download_to_filename(str(tar_path))
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(_PROJECT_DIR, filter="data")
    tar_path.unlink(missing_ok=True)
    print(f"[worker] Code synced to {_PROJECT_DIR} in {time.monotonic() - t0:.1f}s.", flush=True)


def _ensure_venv() -> Path:
    """Create `/content/venvs/translator` (--system-site-packages) once per VM."""
    import shutil

    venv_python = _VENV_DIR / "bin" / "python"
    uv_bin = shutil.which("uv")
    if not venv_python.exists():
        t0 = time.monotonic()
        print(f"[worker] Creating venv {_VENV_DIR} (--system-site-packages)...", flush=True)
        _VENV_DIR.parent.mkdir(parents=True, exist_ok=True)
        created = False
        if uv_bin:
            proc = subprocess.run(
                [uv_bin, "venv", "--system-site-packages", "--python", sys.executable, str(_VENV_DIR)],
                capture_output=True,
                text=True,
            )
            created = proc.returncode == 0
        if not created:
            proc = subprocess.run(
                [sys.executable, "-m", "venv", "--system-site-packages", str(_VENV_DIR)],
                capture_output=True,
                text=True,
            )
            created = proc.returncode == 0
        if not created:
            # Debian/Colab images often omit ensurepip; --without-pip still creates a valid venv.
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "venv",
                    "--system-site-packages",
                    "--without-pip",
                    str(_VENV_DIR),
                ],
                check=True,
            )
        print(f"[worker] Venv ready in {time.monotonic() - t0:.1f}s.", flush=True)

    probe = subprocess.run(
        [
            str(venv_python),
            "-c",
            "import onnxruntime, jaconv, fugashi, unidic_lite",
        ],
        capture_output=True,
    )
    if probe.returncode != 0:
        t0 = time.monotonic()
        pkgs = ["onnxruntime-gpu", "jaconv", "fugashi", "unidic-lite"]
        print(f"[worker] Installing {', '.join(pkgs)} into {_VENV_DIR}...", flush=True)
        venv_pip = _VENV_DIR / "bin" / "pip"
        if uv_bin:
            subprocess.run(
                [uv_bin, "pip", "install", "--python", str(venv_python), "-q", *pkgs],
                check=True,
            )
        elif venv_pip.exists():
            subprocess.run([str(venv_pip), "install", "-q", *pkgs], check=True)
        else:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--python", str(venv_python), "-q", *pkgs],
                check=True,
            )
        print(f"[worker] Packages installed in {time.monotonic() - t0:.1f}s.", flush=True)
    return venv_python


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _kill_pid(pid: int, label: str) -> None:
    if not _pid_alive(pid):
        return
    print(f"[worker] Stopping {label} (pid={pid}) to free GPU VRAM...", flush=True)
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline and _pid_alive(pid):
        time.sleep(0.2)
    if _pid_alive(pid):
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass


def _prune_and_list_other_leases() -> list[str]:
    """Delete expired leases and return names of OTHER projects with live leases."""
    now = time.time()
    others: list[str] = []
    for raw_path in glob.glob(str(_LEASES_DIR / "*.json")):
        path = Path(raw_path)
        data = _read_json(path)
        updated = float(data.get("updated_at", 0))
        ttl = float(data.get("ttl_sec", _LEASE_TTL_SECONDS))
        if now - updated > ttl:
            try:
                path.unlink()
            except OSError:
                pass
            continue
        project = str(data.get("project") or path.stem)
        if project != _PROJECT_NAME:
            others.append(project)
    return others


def _cleanup_orphan_other_worker(live_other_leases: list[str]) -> None:
    """If another project held the GPU last and its lease expired, reap its orphan PID."""
    state = _read_json(_STATE_PATH)
    last_project = str(state.get("last_project") or "")
    if not last_project or last_project == _PROJECT_NAME or last_project in live_other_leases:
        return
    other_pid_file = Path(f"/content/{last_project}/worker.pid")
    if not other_pid_file.exists():
        return
    try:
        pid = int(other_pid_file.read_text(encoding="utf-8").strip())
    except Exception:
        pid = 0
    if pid and _pid_alive(pid):
        _kill_pid(pid, f"orphaned {last_project} worker")
    try:
        other_pid_file.unlink()
    except OSError:
        pass


def _update_state(stopping: bool = False) -> None:
    _atomic_write_json(
        _STATE_PATH,
        {
            "last_project": _PROJECT_NAME,
            "last_used_at": time.time(),
            "stopping": stopping,
        },
    )


class _LeaseKeeper:
    """Maintains `/content/pool/leases/translator.json` while the worker is active."""

    def __init__(self, space_id: str) -> None:
        self._space_id = space_id
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def write(self) -> None:
        _atomic_write_json(
            _LEASE_PATH,
            {
                "project": _PROJECT_NAME,
                "space_id": self._space_id,
                "updated_at": time.time(),
                "ttl_sec": _LEASE_TTL_SECONDS,
            },
        )

    def start(self) -> None:
        self.write()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(_LEASE_REFRESH_SECONDS):
            try:
                self.write()
            except Exception:
                pass

    def stop_and_delete(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        try:
            _LEASE_PATH.unlink()
        except OSError:
            pass


def _pump_stderr(stream) -> None:
    try:
        for line in stream:
            print(line, end="", flush=True)
    except Exception:
        pass


def _cleanup_stale_own_worker() -> None:
    """Reap any stale live `translator` GPU subprocess left in `worker.pid`."""
    if not _WORKER_PID_PATH.exists():
        return
    try:
        pid = int(_WORKER_PID_PATH.read_text(encoding="utf-8").strip())
    except Exception:
        pid = 0
    if pid and pid != os.getpid() and _pid_alive(pid):
        _kill_pid(pid, f"stale {_PROJECT_NAME} worker")
    try:
        _WORKER_PID_PATH.unlink()
    except OSError:
        pass


def _start_gpu_subprocess(venv_python: Path, env: dict[str, str]) -> subprocess.Popen:
    _cleanup_stale_own_worker()
    child_env = dict(env)
    child_env["PYTHONPATH"] = str(_PROJECT_DIR)
    proc = subprocess.Popen(
        [str(venv_python), "-m", "main.colab.gpu_turn"],
        cwd=str(_PROJECT_DIR),
        env=child_env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    if proc.stderr is not None:
        threading.Thread(target=_pump_stderr, args=(proc.stderr,), daemon=True).start()
    _WORKER_PID_PATH.parent.mkdir(parents=True, exist_ok=True)
    _WORKER_PID_PATH.write_text(str(proc.pid), encoding="utf-8")
    try:
        ready_line = proc.stdout.readline() if proc.stdout else ""
        if not ready_line:
            rc = proc.wait(timeout=5)
            raise RuntimeError(f"GPU subprocess exited during startup (code {rc}).")
        ready = json.loads(ready_line)
        if ready.get("status") != "ready":
            raise RuntimeError(f"Unexpected GPU subprocess startup reply: {ready}")
    except Exception:
        _stop_gpu_subprocess(proc)
        raise
    return proc


def _stop_gpu_subprocess(proc: subprocess.Popen | None) -> None:
    if proc is not None:
        try:
            if proc.poll() is None and proc.stdin is not None:
                proc.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
                proc.stdin.flush()
                proc.wait(timeout=8)
        except Exception:
            pass
        if proc.poll() is None:
            _kill_pid(proc.pid, "translator worker")
            try:
                proc.wait(timeout=3)
            except Exception:
                pass
    try:
        _WORKER_PID_PATH.unlink()
    except OSError:
        pass


def main() -> None:
    env = _load_runtime_env()
    space_id = env.get("SPACE_ID", "").strip() or "translator"

    _POOL_DIR.mkdir(parents=True, exist_ok=True)
    _LEASES_DIR.mkdir(parents=True, exist_ok=True)
    _PROJECT_DIR.mkdir(parents=True, exist_ok=True)

    _sync_code_bundle(env)
    venv_python = _ensure_venv()

    lease = _LeaseKeeper(space_id=space_id)
    lease.start()

    lock_fd = os.open(str(_LOCK_PATH), os.O_CREAT | os.O_RDWR, 0o666)
    proc: subprocess.Popen | None = None
    locked = False
    processed = 0

    try:
        while True:
            if not locked:
                print("[worker] Waiting for /content/pool/gpu.lock...", flush=True)
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                locked = True
                lease.write()

            other_leases = _prune_and_list_other_leases()
            _cleanup_orphan_other_worker(other_leases)

            if proc is None or proc.poll() is not None:
                proc = _start_gpu_subprocess(venv_python, env)

            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"cmd": "run_next_job"}) + "\n")
            proc.stdin.flush()
            reply_line = proc.stdout.readline()
            if not reply_line:
                rc = proc.wait(timeout=5)
                raise RuntimeError(f"GPU subprocess terminated unexpectedly (code {rc}).")
            reply = json.loads(reply_line)
            _update_state(stopping=False)
            lease.write()

            status = reply.get("status")
            if status == "ran":
                processed += 1
                folder = reply.get("folder")
                result = reply.get("result")
                print(
                    f"[worker] Completed turn #{processed}: {folder} -> {result}",
                    flush=True,
                )
                if result == "failed":
                    msg = (
                        f"Job '{folder}' failed; halting queue drain for manual inspection."
                    )
                    print(f"[worker] {msg}", flush=True)
                    raise ColabJobFailedError(msg)
                # Handoff check: if another Space (e.g. colorizer) has a live lease,
                # kill our subprocess to free 100% T4 VRAM and release gpu.lock.
                other_leases = _prune_and_list_other_leases()
                if other_leases:
                    print(
                        f"[worker] Live lease(s) detected ({', '.join(other_leases)}); "
                        "freeing VRAM and yielding GPU turn.",
                        flush=True,
                    )
                    _stop_gpu_subprocess(proc)
                    proc = None
                    _update_state(stopping=False)
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    locked = False
                    time.sleep(2.0)
                continue

            if status == "empty":
                print(f"[worker] Queue drained ({processed} job(s) completed).", flush=True)
                break

            raise RuntimeError(f"Unexpected GPU subprocess reply: {reply}")
    finally:
        _stop_gpu_subprocess(proc)
        if locked:
            _update_state(stopping=False)
            lease.stop_and_delete()
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        else:
            lease.stop_and_delete()
        os.close(lock_fd)


if __name__ == "__main__":
    main()
