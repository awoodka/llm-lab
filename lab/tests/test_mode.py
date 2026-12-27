import json
import os
from contextlib import contextmanager

import pytest
from typer.testing import CliRunner

from lab import cli, paths, publish
from lab.gpu import hosted, lock


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """A fake hosted unit: `chat["active"]` is whether it runs, `chat["calls"]` what was done to it and the site."""
    monkeypatch.setattr(hosted, "PAUSED_BY", tmp_path / "paused_by.json")
    monkeypatch.setattr(paths, "HOSTED_JSON", tmp_path / "hosted.json")
    paths.HOSTED_JSON.write_text(json.dumps({"ref": "qwen/64k", "port": 8080}))
    state = {"active": True, "locked": False, "calls": []}
    calls = state["calls"]

    def systemctl(*args):
        calls.append(args[0])

    def start(wait_health=True, timeout_s=600):
        calls.append("start")
        state["active"] = True
        return True

    def stop():
        calls.append("stop")
        state["active"] = False

    @contextmanager
    def fake_lock(purpose, wait=False):
        yield

    monkeypatch.setattr(hosted, "_systemctl", systemctl)
    monkeypatch.setattr(hosted, "hosted_active", lambda: state["active"])
    monkeypatch.setattr(hosted, "start_hosted", start)
    monkeypatch.setattr(hosted, "stop_hosted", stop)
    monkeypatch.setattr(hosted, "is_locked", lambda: state["locked"])
    monkeypatch.setattr(hosted, "gpu_lock", fake_lock)
    monkeypatch.setattr(hosted, "check_power_limit", lambda: None)
    monkeypatch.setattr(hosted, "wait_gpu_idle", lambda: None)
    monkeypatch.setattr(hosted, "wait_cool", lambda: None)
    monkeypatch.setattr(publish, "put_pause", lambda paused, reason=None, ref=None, note=None: calls.append(("pause", paused, reason, note)))
    return state


def lab(*args):
    result = CliRunner().invoke(cli.app, list(args))
    return result.exit_code, result.output


def test_lab_mode_stops_chat_tells_the_site_and_survives_reboots(chat):
    code, out = lab("mode", "lab", "--reason", "training")
    assert code == 0, out
    assert not chat["active"]
    assert chat["calls"] == ["disable", "stop", ("pause", True, "lab", "training")]
    assert lab("mode")[1].startswith("lab: training")


def test_lab_mode_twice_converges_and_keeps_its_start_time(chat):
    lab("mode", "lab", "--reason", "training")
    since = hosted.lab_mode()["since"]
    chat["calls"].clear()
    assert lab("mode", "lab", "--reason", "fine-tuning")[0] == 0
    assert hosted.lab_mode() == {"mode": "lab", "reason": "fine-tuning", "since": since}
    assert ("pause", True, "lab", "fine-tuning") in chat["calls"]


def test_a_shell_without_a_login_session_still_reaches_the_chat_unit(chat, monkeypatch):
    monkeypatch.delenv("XDG_RUNTIME_DIR", raising=False)
    lab("mode")
    assert os.environ["XDG_RUNTIME_DIR"] == f"/run/user/{os.getuid()}"


def test_lab_mode_stops_a_chat_that_systemd_is_about_to_restart(chat):
    chat["active"] = False  # how a crashed unit looks for the 30 seconds before its next start
    lab("mode", "lab", "--reason", "training")
    assert "stop" in chat["calls"]


@pytest.mark.parametrize("reason", [None, "  ", "x" * 81])
def test_lab_mode_needs_a_short_reason(chat, reason):
    code, out = lab("mode", "lab", *(["--reason", reason] if reason is not None else []))
    assert code == 1 and "--reason" in out
    assert hosted.lab_mode() is None and chat["active"]


def test_a_job_in_lab_mode_leaves_chat_off(chat):
    lab("mode", "lab", "--reason", "training")
    chat["calls"].clear()
    with hosted.exclusive_gpu("bench speed gemma/32k"):
        pass
    assert not chat["active"] and chat["calls"] == []


def test_lab_mode_entered_during_a_job_wins_when_the_job_ends(chat):
    with hosted.exclusive_gpu("bench speed gemma/32k"):
        hosted.enter_lab_mode("training")
    assert not chat["active"] and "start" not in chat["calls"]
    assert chat["calls"][-1] == ("pause", True, "lab", "training")


def test_recover_leaves_chat_off_in_lab_mode_and_repeats_the_report(chat):
    lab("mode", "lab", "--reason", "training")
    hosted.PAUSED_BY.write_text(json.dumps({"pid": 2**22 + 1, "purpose": "bench speed gemma/32k"}))  # a dead job
    chat["calls"].clear()
    code, out = lab("hosted", "recover")
    assert code == 0 and "nothing to recover" in out
    assert not chat["active"] and "start" not in chat["calls"]
    assert chat["calls"] == [("pause", True, "lab", "training")]
    assert not hosted.PAUSED_BY.exists()


def test_recover_still_restarts_chat_in_hosting_mode(chat):
    chat["active"] = False
    hosted.PAUSED_BY.write_text(json.dumps({"pid": 2**22 + 1, "purpose": "bench speed gemma/32k"}))
    assert lab("hosted", "recover")[0] == 0
    assert chat["active"] and chat["calls"] == ["start", ("pause", True, "starting", None)]


def test_a_job_that_finds_the_gpu_taken_keeps_the_record_of_who_paused_chat(chat, tmp_path, monkeypatch):
    """`recover` needs it if the job that did pause chat dies."""
    monkeypatch.setattr(hosted, "gpu_lock", lock.gpu_lock)
    for name in ("GPU_LOCK", "GPU_LOCK_HOLDER"):
        monkeypatch.setattr(paths, name, tmp_path / name)
    with hosted.exclusive_gpu("bench speed gemma/32k"):
        with pytest.raises(lock.LockBusy), hosted.exclusive_gpu("serve qwen/64k"):
            pass
        assert hosted.PAUSED_BY.exists()
    assert not hosted.PAUSED_BY.exists() and chat["active"]


@pytest.mark.parametrize("command", [["hosted", "start"], ["promote", "qwen/64k"]])
def test_starting_chat_by_hand_in_lab_mode_points_at_lab_mode_hosting(chat, command):
    lab("mode", "lab", "--reason", "training")
    chat["calls"].clear()
    code, out = lab(*command)
    assert code == 1 and "lab mode hosting" in out
    assert not chat["active"] and chat["calls"] == []


def test_hosting_restores_chat_and_twice_converges(chat):
    lab("mode", "lab", "--reason", "training")
    chat["calls"].clear()
    code, out = lab("mode", "hosting")
    assert code == 0 and "starting" in out
    assert chat["active"] and hosted.lab_mode() is None
    assert chat["calls"] == ["enable", "start", ("pause", True, "starting", None)]
    chat["calls"].clear()
    code, out = lab("mode", "hosting")
    assert code == 0 and "already running" in out
    assert chat["calls"] == ["enable", ("pause", False, None, None)]


def test_hosting_waits_for_a_job_holding_the_gpu(chat):
    lab("mode", "lab", "--reason", "training")
    chat["locked"] = True
    code, out = lab("mode", "hosting")
    assert code == 1 and "GPU is in use" in out
    assert hosted.lab_mode() is not None and not chat["active"]


def test_unreadable_mode_file_keeps_chat_off(chat):
    paths.LAB_MODE.parent.mkdir(parents=True, exist_ok=True)
    paths.LAB_MODE.write_text("{not json")
    assert hosted.lab_mode()["mode"] == "lab"
