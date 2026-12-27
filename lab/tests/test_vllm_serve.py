import hashlib
import json
import shlex
import subprocess
from pathlib import Path

import pytest

from lab import catalog, paths, publish
from lab.catalog import Adapter, ConfigSpec, ModelSpec, ServeParams, Source, VllmParams
from lab.engines.base import get_engine
from lab.engines.vllm import Vllm

HOSTED = "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2"
HOSTED_CMD = (
    "env -u VLLM_API_KEY CUDA_HOME=/usr/local/cuda HOST=127.0.0.1 PORT=8081 "
    "MODEL=/home/alex/qwen-serving/models/Qwen3.8-27B-W4A16-AutoRound-fast SPEC=dflash2 CTX=fast MAX_LEN=65536 "
    "PREFIX_CACHE=1 KV_MEM=5583457484 MAX_SEQS=8 GPU_UTIL=0.93 DFLASH_TOKENS=7 LOOKUP=1 TOOLS=1 VISION=0 "
    "DRAFT=/home/alex/qwen-serving/models/Qwen3.8-27B-DFlash2-W4A16 "
    "'EXTRA_ARGS=--served-model-name qwen3.8-27b-w4a16-autoround-fast/64k-dflash2 --load-format auto' "
    "/bin/bash /home/alex/qwen-serving/single-user/start_qwen.sh"
)


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / "qwen-serving"
    root.mkdir()
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-q", "--allow-empty", "-m", "pin"], check=True)
    monkeypatch.setattr(paths, "QWEN_SERVING", root)
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", True)
    monkeypatch.setattr(paths, "CUDA_HOME", Path("/usr/local/cuda"))
    return root


def _head(root: Path) -> str:
    return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def _model() -> ModelSpec:
    return ModelSpec(slug="qwen3-1.7b", name="Qwen3 1.7B", base="qwen3-1.7b", quant="bf16",
                     source=Source(repo="Qwen/Qwen3-1.7B", revision="r1", path="/w/Qwen3-1.7B"))


def _cfg(commit: str, **params) -> ConfigSpec:
    return ConfigSpec(slug="32k", name="32k", params=ServeParams(launcher_commit=commit, ctx=32768, gpu_util=0.5, **params))


def _adapter(tmp_path: Path, name: str, rank: int = 8) -> Adapter:
    d = tmp_path / "adapters" / name
    d.mkdir(parents=True)
    (d / "adapter_model.safetensors").write_bytes(name.encode() * 100)
    (d / "adapter_config.json").write_text(json.dumps({"r": rank}))
    return Adapter(path=name, sha256=hashlib.sha256(name.encode() * 100).hexdigest())


def test_the_hosted_command_is_byte_identical(monkeypatch):
    monkeypatch.setattr(paths, "QWEN_SERVING", Path("/home/alex/qwen-serving"))
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", True)
    monkeypatch.setattr(paths, "CUDA_HOME", Path("/usr/local/cuda"))
    monkeypatch.setattr(Vllm, "check_checkout", lambda self, p: None)
    model, cfg = catalog.load_config(HOSTED)
    assert isinstance(cfg.params, VllmParams)
    assert shlex.join(get_engine("vllm", cfg).server_argv(model, cfg, host="127.0.0.1", port=8081)) == HOSTED_CMD


def test_any_model_renders_a_plain_vllm_serve_with_every_flag(checkout):
    sha = _head(checkout)
    cfg = _cfg(sha, reasoning_parser="qwen3", tool_parser="hermes")
    argv = get_engine("vllm", cfg).server_argv(_model(), cfg, host="127.0.0.1", port=8081)
    assert argv == [
        "env", "-u", "VLLM_API_KEY", "CUDA_HOME=/usr/local/cuda", str(checkout / "venv/bin/vllm"),
        "serve", "/w/Qwen3-1.7B", "--served-model-name", "qwen3-1.7b/32k", "--host", "127.0.0.1", "--port", "8081",
        "--max-model-len", "32768", "--gpu-memory-utilization", "0.5", "--max-num-seqs", "4",
        "--max-num-batched-tokens", "2048", "--enable-prefix-caching", "--dtype", "auto", "--kv-cache-dtype", "auto",
        "--load-format", "auto", "--reasoning-parser", "qwen3", "--enable-auto-tool-choice", "--tool-call-parser", "hermes",
    ]  # fmt: skip


def test_lora_adapters_are_served_under_their_own_ids(checkout, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ADAPTERS", tmp_path / "adapters")
    cfg = _cfg(_head(checkout), lora={"chat-ft": _adapter(tmp_path, "chat-ft"), "sql-ft": _adapter(tmp_path, "sql-ft", rank=16)},
               extra_args=["--seed", "0"])
    argv = get_engine("vllm", cfg).server_argv(_model(), cfg, host="127.0.0.1", port=8081)
    lora = argv[argv.index("--enable-lora"):]
    assert lora == [
        "--enable-lora", "--lora-modules", f"chat-ft={tmp_path}/adapters/chat-ft", f"sql-ft={tmp_path}/adapters/sql-ft",
        "--max-loras", "2", "--max-lora-rank", "16", "--seed", "0",
    ]  # fmt: skip
    shown = get_engine("vllm", cfg).display_command(_model(), cfg)
    assert shown.startswith("CUDA_HOME=/usr/local/cuda vllm serve /w/Qwen3-1.7B ") and "chat-ft=chat-ft" in shown


def test_an_adapter_whose_bytes_or_rank_differ_is_refused(checkout, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "ADAPTERS", tmp_path / "adapters")
    a = _adapter(tmp_path, "ft", rank=32)
    eng = Vllm(root=checkout)
    with pytest.raises(ValueError, match="config pins 000000000000"):
        eng.server_argv(_model(), _cfg(_head(checkout), lora={"ft": a.model_copy(update={"sha256": "0" * 64})}), host="h", port=1)
    with pytest.raises(ValueError, match="rank 32, above the config's max_lora_rank 16"):
        eng.server_argv(_model(), _cfg(_head(checkout), lora={"ft": a}), host="h", port=1)


def test_the_adapter_is_part_of_the_configs_identity():
    a = Adapter(path="ft", sha256="a" * 64)
    base = catalog.config_hash(_model(), _cfg("c" * 40))
    with_ft = catalog.config_hash(_model(), _cfg("c" * 40, lora={"ft": a}))
    retrained = catalog.config_hash(_model(), _cfg("c" * 40, lora={"ft": a.model_copy(update={"sha256": "b" * 64})}))
    assert len({base, with_ft, retrained}) == 3


def test_a_config_is_a_launcher_run_or_a_plain_serve_by_its_fields(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CATALOG", tmp_path / "catalog")
    catalog.save_model(_model())
    catalog.save_config("qwen3-1.7b", _cfg("c" * 40, lora={"ft": Adapter(path="ft", sha256="a" * 64)}))
    _, cfg = catalog.load_config("qwen3-1.7b/32k")
    assert isinstance(cfg.params, ServeParams) and cfg.params.lora["ft"].path == "ft"
    with pytest.raises(ValueError):
        ConfigSpec.model_validate({"slug": "x", "name": "x", "params": {"launcher_commit": "c", "ctx": 1, "gpu_util": 0.5, "spec": "off"}})
    with pytest.raises(ValueError, match="adapter ids"):
        _cfg("c" * 40, lora={"Bad Name": Adapter(path="ft", sha256="a" * 64)})


def test_the_comparison_arms_render_from_the_launcher(monkeypatch):
    monkeypatch.setattr(Vllm, "check_checkout", lambda self, p: None)
    monkeypatch.setattr(paths, "QWEN_SERVING", Path("/q"))
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", True)
    for ref, spec in [("qwen3.8-27b-w4a16-autoround/64k-nospec", "off"), ("qwen3.8-27b-w4a16-autoround/64k-dflash2", "dflash2")]:
        model, cfg = catalog.load_config(ref)
        env = dict(a.split("=", 1) for a in get_engine("vllm", cfg).server_argv(model, cfg, host="127.0.0.1", port=1)[3:-2])
        assert env["SPEC"] == spec and env["MODEL"] == "/q/models/Qwen3.8-27B-W4A16-AutoRound"
        assert ("DRAFT" in env) == (spec == "dflash2")
        publish.check_no_local_paths({"cmd": get_engine("vllm", cfg).display_command(model, cfg)})
