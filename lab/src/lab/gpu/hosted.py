"""The always-on hosted model (systemd user unit), the pause/resume flow around GPU jobs, and the two modes.

Order matters: the hosted unit's ExecStartPre refuses to start while gpu.lock is held,
so the hosted model is restarted only *after* the lock is released.

Hosting mode is the default. Lab mode (paths.LAB_MODE exists) keeps chat off across jobs, crashes and reboots:
nothing in the lab starts the hosted model again until `lab mode hosting`.
"""

import json
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

import httpx
import pynvml

from lab import paths
from lab.gpu.lock import LockBusy, gpu_lock, is_locked, read_holder
from lab.gpu.power import check_power_limit

UNIT = "lab-hosted.service"
PAUSED_BY = paths.STATE / "paused_by.json"
IDLE_VRAM_MB = 300


class GpuBusy(RuntimeError):
    pass


def _systemctl(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["systemctl", "--user", *args], capture_output=True, text=True)


def hosted_active() -> bool:
    try:
        return _systemctl("is-active", "--quiet", UNIT).returncode == 0
    except FileNotFoundError:
        return False


def hosted_state() -> dict | None:
    try:
        return json.loads(paths.HOSTED_JSON.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def stop_hosted() -> None:
    _systemctl("stop", UNIT)


def start_hosted(wait_health: bool = True, timeout_s: float = 600) -> bool:
    r = _systemctl("start", UNIT)
    if r.returncode != 0:
        print(f"warning: failed to start {UNIT}: {r.stderr.strip()}", file=sys.stderr)
        return False
    return wait_for_health(timeout_s) if wait_health else True


def wait_for_health(timeout_s: float = 600) -> bool:
    state = hosted_state()
    if not state:
        return False
    url = f"http://127.0.0.1:{state['port']}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            if httpx.get(url, timeout=2).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        if not hosted_active():
            return False
        time.sleep(2)
    return False


def gpu_vram_used_mb(gpu_index: int = 0) -> float:
    from lab.telemetry import vram_used_mb

    pynvml.nvmlInit()
    return vram_used_mb(pynvml.nvmlDeviceGetHandleByIndex(gpu_index))


def gpu_temp_c(gpu_index: int = 0) -> int:
    pynvml.nvmlInit()
    return pynvml.nvmlDeviceGetTemperature(pynvml.nvmlDeviceGetHandleByIndex(gpu_index), pynvml.NVML_TEMPERATURE_GPU)


def wait_gpu_idle(timeout_s: float = 90) -> None:
    """PIDs are not visible across the LXC pid namespace, so idleness is judged by VRAM in use."""
    deadline = time.monotonic() + timeout_s
    while (used := gpu_vram_used_mb()) > IDLE_VRAM_MB:
        if time.monotonic() > deadline:
            raise GpuBusy(
                f"{used:.0f} MiB VRAM still in use after stopping the hosted model; "
                "another GPU process is running (e.g. a manual vLLM server in tmux)"
            )
        time.sleep(1)


def wait_cool(max_temp_c: int = 45, timeout_s: float = 600) -> None:
    deadline = time.monotonic() + timeout_s
    while (t := gpu_temp_c()) > max_temp_c and time.monotonic() < deadline:
        print(f"cooling down: GPU {t} °C > {max_temp_c} °C", file=sys.stderr)
        time.sleep(10)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _report_pause(paused: bool, purpose: str = "") -> None:
    """Tell the site why the chat model is down, or that it's back.

    Never raises: a GPU job must not fail or stall because the site is unreachable (put_pause gives up after about a second).
    """
    try:
        from lab.publish import put_pause

        words = purpose.split()
        reason = words[0] if words and words[0] in ("bench", "serve", "evals") else None
        ref = next((w for w in words if "/" in w), None)
        put_pause(paused, reason if paused else None, ref if paused else None)
    except Exception:  # noqa: BLE001
        pass


def report_starting(ref: str | None = None) -> None:
    """Tell the site the hosted model is loading. vLLM takes minutes, and the site's health probe alone would say offline."""
    try:
        from lab.publish import put_pause

        state = hosted_state()
        put_pause(True, "starting", ref or (state or {}).get("ref"))
    except Exception:  # noqa: BLE001
        pass


def lab_mode() -> dict | None:
    """`{"mode": "lab", "reason", "since"}` while in lab mode, None while hosting."""
    try:
        return json.loads(paths.LAB_MODE.read_text())
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError):
        # Fail closed: restarting chat under a running training job could take its VRAM.
        return {"mode": "lab", "reason": "mode file unreadable", "since": None}


def report_lab_mode(mode: dict) -> None:
    """Tell the site chat is off on purpose. Unlike a job's pause, the site never treats this one as stale."""
    try:
        from lab.publish import put_pause

        put_pause(True, "lab", None, note=mode["reason"])
    except Exception:  # noqa: BLE001
        pass


def enter_lab_mode(reason: str) -> dict:
    """Stop chat until `lab mode hosting`. Running it again only updates the reason."""
    mode = {"mode": "lab", "reason": reason, "since": (lab_mode() or {}).get("since") or time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    paths.LAB_MODE.parent.mkdir(parents=True, exist_ok=True)
    # Before stopping chat, so a job finishing or the recover timer can't start it again in between.
    paths.LAB_MODE.write_text(json.dumps(mode))
    _systemctl("disable", UNIT)  # so a reboot doesn't bring chat back either
    if hosted_active():
        stop_hosted()
    report_lab_mode(mode)
    return mode


def enter_hosting_mode() -> str:
    """Leave lab mode and start chat. Refuses while a job holds the GPU, since the unit can't start until it ends."""
    if is_locked():
        raise LockBusy(f"GPU is in use by {read_holder() or 'an unknown holder'}; run `lab mode hosting` again once it ends")
    paths.LAB_MODE.unlink(missing_ok=True)
    if hosted_state() is None:
        _report_pause(False)
        return "hosting mode; no model is promoted yet (`lab promote <ref>`)"
    _systemctl("enable", UNIT)
    if hosted_active():
        _report_pause(False)
        return "hosting mode; chat is already running"
    if not start_hosted(wait_health=False):
        raise RuntimeError(f"left lab mode, but {UNIT} failed to start (see: journalctl --user -u {UNIT})")
    report_starting()
    return "hosting mode; chat is starting"


def recover_paused_hosted() -> bool:
    """If a GPU job died without resuming the hosted model, resume it. Returns True if it acted."""
    try:
        info = json.loads(PAUSED_BY.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    if _pid_alive(info.get("pid", -1)) or is_locked():
        return False
    PAUSED_BY.unlink(missing_ok=True)
    if lab_mode():
        return False
    if not hosted_active():
        print(f"recovering: restarting hosted model paused by dead job {info}", file=sys.stderr)
        if start_hosted(wait_health=False):
            report_starting()
            return True
    _report_pause(False)
    return True


@contextmanager
def exclusive_gpu(purpose: str, wait: bool = False, keep_paused: bool = False, cool: bool = True) -> Iterator[None]:
    was_active = False
    try:
        with gpu_lock(purpose, wait=wait):
            # Before touching the hosted model, so a refusal never pauses chat.
            check_power_limit()
            was_active = hosted_active()
            if was_active:
                PAUSED_BY.write_text(json.dumps({"pid": os.getpid(), "purpose": purpose}))
                print("pausing hosted model…", file=sys.stderr)
                stop_hosted()
                # Before the idle and cool-down waits, so the report never lands inside a measured window.
                _report_pause(True, purpose)
            wait_gpu_idle()
            if cool:
                wait_cool()
            yield
    finally:
        if was_active:
            if mode := lab_mode():
                # Lab mode began during the job: chat stays off, and this job's own pause report must not stand.
                report_lab_mode(mode)
            elif not keep_paused and start_hosted(wait_health=False):
                print("resuming hosted model…", file=sys.stderr)
                report_starting()
            else:
                _report_pause(False)
            PAUSED_BY.unlink(missing_ok=True)
