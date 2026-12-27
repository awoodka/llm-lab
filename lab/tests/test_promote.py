import json
import signal
import subprocess
from contextlib import contextmanager

import pytest
from typer.testing import CliRunner

from lab import catalog, cli, paths, publish
from lab.catalog import ConfigSpec, ModelSpec, ScriptParams, Source, VllmParams
from lab.engines.vllm import Vllm
from lab.gpu import hosted
from lab.gpu.power import PowerLimitTooHigh

OLD, NEW = "old-w4a16/c", "new-w4a16/c"


@pytest.fixture
def calls(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CATALOG", tmp_path / "catalog")
    monkeypatch.setattr(paths, "HOSTED_SH", tmp_path / "hosted.sh")
    monkeypatch.setattr(paths, "HOSTED_JSON", tmp_path / "hosted.json")
    monkeypatch.setattr(paths, "QWEN_SERVING", tmp_path / "qwen-serving")
    monkeypatch.setattr(hosted, "PAUSED_BY", tmp_path / "paused_by.json")
    monkeypatch.setattr(Vllm, "check_checkout", lambda self, p: None)
    for ref in (OLD, NEW):
        slug = ref.split("/")[0]
        catalog.save_model(ModelSpec(slug=slug, name=slug, base="b", quant="W4A16", source=Source(path=f"/models/{slug}")))
        catalog.save_config(slug, ConfigSpec(slug="c", name="c", params=VllmParams(launcher="single-user/start_qwen.sh", launcher_commit="a" * 40)))
    paths.HOSTED_SH.write_text("#!/bin/sh\nexec old\n")
    paths.HOSTED_JSON.write_text(json.dumps({"ref": OLD, "config_hash": "old", "port": 8080}))

    calls = []

    @contextmanager
    def fake_lock(purpose, wait=False):
        yield

    monkeypatch.setattr(cli, "gpu_lock", fake_lock)
    monkeypatch.setattr(cli, "_install_unit", lambda: None)
    monkeypatch.setattr(cli, "check_power_limit", lambda: 250.0)
    monkeypatch.setattr(hosted, "hosted_active", lambda: True)
    monkeypatch.setattr(hosted, "stop_hosted", lambda: calls.append("stop"))
    monkeypatch.setattr(hosted, "wait_gpu_idle", lambda: None)
    monkeypatch.setattr(publish, "put_hosted", lambda ref: calls.append(("put_hosted", ref)))
    monkeypatch.setattr(publish, "put_pause", lambda paused, reason=None, ref=None, note=None: calls.append(("pause", paused, reason, ref)))
    return calls


def _hosted_ref() -> str:
    return json.loads(paths.HOSTED_JSON.read_text())["ref"]


def _start_with(monkeypatch, calls, *healthy):
    answers = iter(healthy)
    def start(wait_health=True, timeout_s=600):
        calls.append(("start", _hosted_ref(), timeout_s))
        return next(answers)

    monkeypatch.setattr(hosted, "start_hosted", start)


def test_promote_switches_the_hosted_model_and_tells_the_site(calls, monkeypatch):
    _start_with(monkeypatch, calls, True)
    result = CliRunner().invoke(cli.app, ["promote", NEW])
    assert result.exit_code == 0, result.output
    assert calls == ["stop", ("pause", True, "starting", NEW), ("start", NEW, 1500), ("put_hosted", NEW), ("pause", False, None, None)]
    assert json.loads(paths.HOSTED_JSON.read_text())["engine"] == "vllm"
    assert "/models/new-w4a16" in paths.HOSTED_SH.read_text()


@pytest.mark.parametrize("engine", ["vllm", "llama.cpp"])
def test_failed_promote_rolls_back_to_the_previous_model(calls, monkeypatch, engine):
    paths.HOSTED_JSON.write_text(json.dumps({"ref": OLD, "engine": engine, "config_hash": "old", "port": 8080}))
    _start_with(monkeypatch, calls, False, True)
    result = CliRunner().invoke(cli.app, ["promote", NEW])
    assert result.exit_code == 1
    assert f"rolled back to {OLD}, which is healthy again" in result.output
    assert [c for c in calls if c[0] != "pause"] == ["stop", ("start", NEW, 1500), "stop", ("start", OLD, 1500)]
    assert ("pause", True, "starting", OLD) in calls
    assert _hosted_ref() == OLD and paths.HOSTED_SH.read_text() == "#!/bin/sh\nexec old\n"


def test_a_gpu_that_stays_busy_brings_the_previous_model_back(calls, monkeypatch):
    def busy():
        raise hosted.GpuBusy("900 MiB VRAM still in use")

    monkeypatch.setattr(hosted, "wait_gpu_idle", busy)
    _start_with(monkeypatch, calls, True)
    result = CliRunner().invoke(cli.app, ["promote", NEW])
    assert result.exit_code == 1 and "900 MiB" in result.output and f"rolled back to {OLD}" in result.output
    assert ("start", OLD, 1500) in calls and ("start", NEW, 1500) not in calls
    assert _hosted_ref() == OLD


def test_a_promoted_start_script_becomes_the_server_so_systemd_signals_the_real_process(calls, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    root = tmp_path / "glimmer"
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    (root / "run.sh").write_text("echo $$; exec sleep 300\n")
    (root / "stamp").touch()
    git = ["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t"]
    subprocess.run([*git, "add", "."], check=True)
    subprocess.run([*git, "commit", "-qm", "pin"], check=True)
    commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    params = ScriptParams(repo="o/glimmer", commit=commit, checkout="glimmer", script="run.sh", stamp="stamp", weights_env="MODELS",
                          ctx_env="CTX", ctx=1024)
    catalog.save_model(ModelSpec(slug="glimmer", name="g", base="b", engine="llama.cpp", quant="Q4", source=Source(path="/models/g")))
    catalog.save_config("glimmer", ConfigSpec(slug="c", name="c", params=params))
    _start_with(monkeypatch, calls, True)
    result = CliRunner().invoke(cli.app, ["promote", "glimmer/c"])
    assert result.exit_code == 0, result.output
    with subprocess.Popen([paths.HOSTED_SH], stdout=subprocess.PIPE, text=True) as unit:
        server_pid = int(unit.stdout.readline())
        unit.terminate()
    assert server_pid == unit.pid and unit.returncode == -signal.SIGTERM


def test_failed_re_promote_of_the_same_model_just_stops(calls, monkeypatch):
    _start_with(monkeypatch, calls, False)
    result = CliRunner().invoke(cli.app, ["promote", OLD])
    assert result.exit_code == 1
    assert "no previous model to roll back to" in result.output
    assert [c for c in calls if c[0] != "pause"] == ["stop", ("start", OLD, 1500), "stop"]


def test_promote_refuses_above_the_power_cap_without_touching_anything(calls, monkeypatch):
    def too_high():
        raise PowerLimitTooHigh("GPU power limit is 280 W, above the 250 W maximum")

    monkeypatch.setattr(cli, "check_power_limit", too_high)
    result = CliRunner().invoke(cli.app, ["promote", NEW])
    assert result.exit_code == 1 and "280 W" in result.output
    assert calls == [] and _hosted_ref() == OLD
