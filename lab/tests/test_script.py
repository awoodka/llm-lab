import json
import subprocess
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from lab import catalog, cli, paths, publish
from lab.catalog import ConfigSpec, ModelSpec
from lab.engines.base import get_engine
from lab.engines.vllm import CheckoutMismatch

QWEN = "qwen4-35b-a3b-nvfp4-hyperqwen/96k-mtp"
GLIMMER = "glimmer-1.5-30b-int4-turbo/256k-dflash"

#: Every config that existed before ScriptParams, and its hash. A run is filed under this hash.
EXISTING = {
    "qwen3.8-27b-w4a16-autoround/64k-dflash2": "9c9bd5e9477f81ae8b272824dab00a1c7ca3a0f4aabbb96bb5cd119972485f8d",
    "qwen3.8-27b-w4a16-autoround/64k-nospec": "fe70fcaf4f16b1680bf4911854dcac8b3f76db89625210217a374431f846d03b",
    "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2": "fe91aca6edc81062fb2d45bf5285ad6e57f83df75020cddc1b16805615d6bb76",
    "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2-focused": "ddffb99b44154c726098def771abcfe437983bce46075f17630b7e466394dec7",
    "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2-fork-off": "244213e43f3b21aa469a445c0df899cf9a738e940f6b354cfc1cbcc3b72e6b2e",
    "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2-penalty100": "9226efc8cd738d7507b109f3cb2d6e16152d35b8a8e30522c2f4faff4c91bea5",
    "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2-penalty6": "7321f4b5f3f664474bfc4338ab9a47d9291e39f1fb86d5b0ef437272d6c531a4",
}


def _git(root: Path, *args: str) -> str:
    who = ("-c", "user.email=t@t", "-c", "user.name=t")
    return subprocess.run(["git", "-C", str(root), *who, *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """A catalog entry whose checkout is a stand-in under a temporary home. Its script prints what it was given."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(paths, "CUDA_HOME", Path("/opt/cuda"))

    def install(ref: str) -> tuple[ModelSpec, ConfigSpec, Path]:
        model, cfg = catalog.load_config(ref)
        root = tmp_path / cfg.params.checkout
        script, stamp = root / cfg.params.script, root / cfg.params.stamp
        script.parent.mkdir(parents=True, exist_ok=True)
        script.write_text("pwd; printf '%s\\n' \"$@\"; echo --; env\n")
        (root / ".gitignore").write_text("venv-qwen4/\nllama.cpp/\n")
        _git(tmp_path, "init", "-q", str(root))
        _git(root, "add", ".")
        _git(root, "commit", "-qm", "pin")
        stamp.parent.mkdir(parents=True)
        stamp.write_text("patchhash\n")
        params = cfg.params.model_copy(update={"commit": _git(root, "rev-parse", "HEAD")})
        return model, cfg.model_copy(update={"params": params}), root

    return install


def _launch(model: ModelSpec, cfg: ConfigSpec) -> tuple[str, list[str], dict[str, str]]:
    argv = get_engine(model.engine, cfg).server_argv(model, cfg, host="127.0.0.1", port=8082)
    out = subprocess.run(argv, capture_output=True, text=True, check=True).stdout
    given, env = out.split("\n--\n")
    cwd, *args = given.split("\n")
    shell_own = {"PWD", "SHLVL", "_", "OLDPWD"}
    return cwd, args, {k: v for k, v in (ln.split("=", 1) for ln in env.splitlines()) if k not in shell_own}


@pytest.mark.parametrize(("ref", "args", "env"), [
    (QWEN,
     ["--default-chat-template-kwargs", '{"reasoning_effort":"xhigh"}', "--enable-prompt-tokens-details",
      "--served-model-name", QWEN, "--host", "127.0.0.1"],
     {"MODE": "agent", "LOW_RAM": "1", "KVM": "1850000000", "VENV": "venv-qwen4", "MML": "98304",
      "MODEL": "{home}/models/hyperqwen/Qwen4-35B-A3B-HyperQwen"}),
    (GLIMMER,
     ["--cache-ram", "0", "--min-p", "0", "--alias", GLIMMER, "--host", "127.0.0.1"],
     {"CTX": "262144", "MODELS": "{home}/models/glimmer-turbo"}),
])  # fmt: skip
def test_the_script_gets_exactly_this_and_nothing_from_the_callers_environment(installed, tmp_path, monkeypatch, ref, args, env):
    for name in ("VLLM_API_KEY", "LLAMA_API_KEY", "LLAMA_ARG_HOST", "HQ_W4", "SEQS"):
        monkeypatch.setenv(name, "leaked")
    model, cfg, root = installed(ref)
    cwd, got_args, got_env = _launch(model, cfg)
    assert cwd == str(root)
    assert got_args == args
    assert got_env == {
        "HOME": str(tmp_path), "LANG": "C.UTF-8", "PATH": "/opt/cuda/bin:/usr/local/bin:/usr/bin:/bin", "CUDA_HOME": "/opt/cuda",
        "PORT": "8082", **{k: v.format(home=tmp_path) for k, v in env.items()},
    }  # fmt: skip


def test_a_checkout_that_is_not_the_pinned_install_is_refused(installed):
    model, cfg, root = installed(GLIMMER)
    engine = get_engine(model.engine, cfg)
    engine.check_checkout()
    (root / "run.sh").write_text("echo edited\n")
    with pytest.raises(CheckoutMismatch, match="local changes"):
        engine.server_argv(model, cfg, host="127.0.0.1", port=8082)
    _git(root, "commit", "-qam", "moved on")
    with pytest.raises(CheckoutMismatch, match="pins NevermindNilas/glimmer-turbo"):
        engine.check_checkout()
    _git(root, "reset", "-q", "--hard", "HEAD~1")
    (root / cfg.params.stamp).unlink()
    with pytest.raises(CheckoutMismatch, match="has not finished"):
        engine.check_checkout()


@pytest.mark.parametrize("name", ["PORT", "MODELS", "CTX"])
def test_a_config_may_not_set_what_the_lab_sets(name):
    params = catalog.load_config(GLIMMER)[1].params.model_dump()
    with pytest.raises(ValidationError, match=f"may not set {name}"):
        ConfigSpec(slug="x", name="x", params={**params, "env": {name: "1"}})


@pytest.mark.parametrize("ref", [QWEN, GLIMMER])
def test_what_a_run_publishes_has_no_local_path(installed, ref):
    model, cfg, _ = installed(ref)
    engine = get_engine(model.engine, cfg)
    published = {"params": cfg.params.model_dump(mode="json"), "command": engine.display_command(model, cfg),
                 "engine": engine.build_info().model_dump(mode="json")}  # fmt: skip
    publish.check_no_local_paths(published)
    publish.check_no_secrets(published)
    assert ref in published["command"]


def test_the_version_comes_from_the_installed_engine(installed):
    model, cfg, root = installed(QWEN)
    (root / "venv-qwen4/lib/python3.12/site-packages/vllm-0.35.0rc1+gabc.dist-info").mkdir()
    b = get_engine(model.engine, cfg).build_info()
    assert (b.engine, b.version, b.extra["patch_stamp"]) == ("vllm", "0.35.0rc1+gabc", "patchhash")
    model, cfg, root = installed(GLIMMER)
    clone = root / "llama.cpp"
    _git(clone, "init", "-q")
    _git(clone, "commit", "-q", "--allow-empty", "-m", "upstream")
    b = get_engine(model.engine, cfg).build_info()
    assert (b.engine, b.version) == ("llama.cpp", _git(clone, "rev-parse", "--short=9", "HEAD"))


def test_glimmers_name_is_the_one_its_server_lists():
    """run.sh passes its own --alias too, and llama-server lists the first alias in sorted order."""
    assert min(GLIMMER, "muse-glimmer-1.5-30b") == GLIMMER


def test_no_existing_config_changed_its_hash():
    assert {ref: catalog.config_hash(*catalog.load_config(ref)) for ref in EXISTING} == EXISTING


def test_doctor_reports_a_ready_and_an_unfinished_install(installed):
    lines = []
    model, cfg, root = installed(QWEN)
    (root / "venv-qwen4/lib/python3.12/site-packages/vllm-0.35.0.dist-info").mkdir()
    cli._doctor_script(lambda *a: lines.append(a), model, cfg)
    (root / cfg.params.stamp).unlink()
    cli._doctor_script(lambda *a: lines.append(a), model, cfg)
    assert [ok for ok, *_ in lines] == [True, False]
    assert "has not finished" in lines[1][2]


def _llama(handler) -> tuple[httpx.Client, object]:
    model, cfg = catalog.load_config(GLIMMER)
    return httpx.Client(transport=httpx.MockTransport(handler)), get_engine(model.engine, cfg).dialect(model, cfg)


def test_llama_prompt_count_leaves_out_what_the_proxy_strips():
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/chat/completions/input_tokens"
        assert json.loads(req.content) == {"messages": [{"role": "user", "content": "hi"}], "tools": []}
        return httpx.Response(200, json={"object": "response.input_tokens", "input_tokens": 159})

    client, dialect = _llama(handler)
    body = {"messages": [{"role": "user", "content": "hi"}], "tools": [], "reasoning_effort": "low", "temperature": 0.2}
    assert dialect.count_prompt(client, "http://x", body) == 159


def test_thinking_tokens_are_counted_where_the_server_does_not_report_them(tmp_path):
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/tokenize"
        return httpx.Response(200, json={"tokens": json.loads(req.content)["content"].split()})

    client, dialect = _llama(handler)
    assert dialect.count_reasoning(client, "http://x", "let me think") == 3
    assert dialect.count_reasoning(client, "http://x", "") == 0
    down, _ = _llama(lambda req: httpx.Response(503))
    assert dialect.count_reasoning(down, "http://x", "let me think") is None

    from lab.engines.vllm import VllmDialect

    model, cfg = catalog.load_config(QWEN)
    vllm = VllmDialect(QWEN, tmp_path, cfg.params)
    assert vllm.count_reasoning(down, "http://x", "let me think") is None, "vLLM's usage already has it"


def test_llama_props_keep_what_a_run_needs_and_drop_the_model_path():
    client, dialect = _llama(lambda req: httpx.Response(200, json={
        "default_generation_settings": {"n_ctx": 262144, "params": {"temperature": 1.0, "min_p": 0.05, "grammar": ""}},
        "total_slots": 1, "model_alias": GLIMMER, "model_path": "/home/someone/m.gguf", "build_info": "b1-abc",
        "chat_template_caps": {"supports_tools": True}, "chat_template": "...",
    }))  # fmt: skip
    props = dialect.props(client, "http://x")
    assert (props["served_model"], props["n_ctx"], props["total_slots"]) == (GLIMMER, 262144, 1)
    assert props["sampling"] == {"temperature": 1.0, "min_p": 0.05}
    publish.check_no_local_paths(props)


def test_a_one_slot_server_refuses_parallel_evals():
    _, dialect = _llama(lambda req: httpx.Response(500))
    cfg = catalog.load_config(GLIMMER)[1]
    assert dialect.eval_launch(cfg, 1) == (cfg, {})
    with pytest.raises(ValueError, match="one request at a time"):
        dialect.eval_launch(cfg, 2)
