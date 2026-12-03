import json
import subprocess
from pathlib import Path

import httpx
import pytest

from lab import catalog, paths, publish
from lab.catalog import ConfigSpec, ModelSpec, Source, VllmParams
from lab.engines.base import get_engine
from lab.engines.vllm import CheckoutMismatch, Vllm, VllmDialect

SHA = "bae2023ffc98753d337d2d2041784a277599a4c4"
REF = "qwen3.8-27b-w4a16-autoround-fast/64k-dflash2"


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def checkout(tmp_path):
    """A stand-in launcher repo: one commit, a patch series with a superseded patch, a venv with a tiny vllm package."""
    root = tmp_path / "qwen-serving"
    site = root / "venv/lib/python3.12/site-packages/vllm"
    site.mkdir(parents=True)
    (site / "a.py").write_text("x = 1\nnew line that the first patch added here\n")
    (site / "b.py").write_text("y = 2\nrewritten by the second patch, long enough to count\n")
    patches = root / "patches"
    patches.mkdir()
    (patches / "series").write_text("# order\nfirst.patch\nold.patch\ndflash2-backport.patch\nnew.patch\n")
    (patches / "first.patch").write_text(
        "--- a/a.py\n+++ b/a.py\n@@ -1 +1,2 @@\n x = 1\n+new line that the first patch added here\n"
    )
    (patches / "old.patch").write_text(
        "--- a/b.py\n+++ b/b.py\n@@ -1 +1,2 @@\n y = 2\n+the old patch's line, which the new one replaced\n"
    )
    (patches / "new.patch").write_text(
        "Supersedes: old.patch\n--- a/b.py\n+++ b/b.py\n@@ -1 +1,2 @@\n y = 2\n+rewritten by the second patch, long enough to count\n"
    )
    (patches / "_check_applied.py").write_text("import sys\nsys.exit(1)\n")
    (root / "venv/bin").mkdir(parents=True)
    (root / "venv/bin/python").symlink_to(Path(subprocess.run(["which", "python3"], capture_output=True, text=True).stdout.strip()))
    (root / "single-user").mkdir()
    (root / "single-user/start_qwen.sh").write_text("#!/bin/bash\n")
    _git(root.parent, "init", "-q", str(root))
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "add", "patches", "single-user")
    _git(root, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "pin")
    return root


def _model() -> ModelSpec:
    return ModelSpec(
        slug="qwen3.8-27b-w4a16-autoround-fast", name="Q", base="qwen3.8-27b", engine="vllm", format="safetensors",
        quant="W4A16", source=Source(repo="dbirks/x", revision="r1", path="models/fast"), artifacts={"draft": "syvai/d@r2"},
    )


def _cfg(commit: str, **params) -> ConfigSpec:
    return ConfigSpec(slug="64k-dflash2", name="c", params=VllmParams(launcher="single-user/start_qwen.sh", launcher_commit=commit,
                                                                      draft="models/draft", **params))


def test_server_argv_renders_every_knob_on_localhost_without_a_key(checkout, monkeypatch):
    monkeypatch.setattr(paths, "QWEN_SERVING", checkout)
    eng = Vllm(root=checkout)
    argv = eng.server_argv(_model(), _cfg(_git(checkout, "rev-parse", "HEAD")), host="127.0.0.1", port=8080)
    assert argv[:3] == ["env", "-u", "VLLM_API_KEY"]
    assert argv[-2:] == ["/bin/bash", str(checkout / "single-user/start_qwen.sh")]
    env = dict(a.split("=", 1) for a in argv[3:-2])
    assert env == {
        "CUDA_HOME": str(paths.CUDA_HOME),
        "HOST": "127.0.0.1", "PORT": "8080", "MODEL": str(checkout / "models/fast"), "SPEC": "dflash2", "CTX": "fast",
        "MAX_LEN": "65536", "PREFIX_CACHE": "1", "KV_MEM": "5583457484", "MAX_SEQS": "8", "GPU_UTIL": "0.93",
        "DFLASH_TOKENS": "7", "LOOKUP": "1", "TOOLS": "1", "VISION": "0", "DRAFT": str(checkout / "models/draft"),
        "EXTRA_ARGS": "--served-model-name qwen3.8-27b-w4a16-autoround-fast/64k-dflash2 --load-format auto",
    }  # fmt: skip


def test_the_launcher_is_told_the_real_toolkit_root(monkeypatch):
    """flashinfer JIT-compiles at boot: without CUDA_HOME it follows `which nvcc` to /usr, which has no headers."""
    monkeypatch.setattr(paths, "CUDA_HOME", Path("/opt/cuda-13"))
    env = Vllm(root=Path("/q")).launch_env(_model(), _cfg(SHA), host="127.0.0.1", port=1, weights="w", draft=None)
    assert env["CUDA_HOME"] == "/opt/cuda-13"
    with pytest.raises(ValueError, match="may not set CUDA_HOME"):
        Vllm(root=Path("/q")).launch_env(_model(), _cfg(SHA, env={"CUDA_HOME": "/usr"}), host="127.0.0.1", port=1, weights="w", draft=None)


def test_prefix_cache_off_is_really_off():
    env = Vllm(root=Path("/q")).launch_env(_model(), _cfg(SHA, prefix_cache=False), host="127.0.0.1", port=1, weights="w", draft=None)
    assert env["PREFIX_CACHE"] == "0" and env["EXTRA_ARGS"].endswith("--no-enable-prefix-caching")


@pytest.mark.parametrize(("params", "match"), [
    (dict(env={"HOST": "0.0.0.0"}), "may not set HOST"),
    (dict(env={"VLLM_API_KEY": "x"}), "may not set VLLM_API_KEY"),
    (dict(extra_args=["--chat-template", "a b"]), "splits EXTRA_ARGS"),
])  # fmt: skip
def test_launch_env_refuses_what_the_launcher_would_mangle_or_expose(params, match):
    with pytest.raises(ValueError, match=match):
        Vllm(root=Path("/q")).launch_env(_model(), _cfg(SHA, **params), host="127.0.0.1", port=1, weights="w", draft=None)


def test_refuses_an_unpinned_checkout_or_a_key_file(checkout):
    eng = Vllm(root=checkout)
    with pytest.raises(CheckoutMismatch, match="pins bae2023ffc98"):
        eng.server_argv(_model(), _cfg(SHA), host="127.0.0.1", port=8080)
    (checkout / "api_key.txt").write_text("secret")
    with pytest.raises(CheckoutMismatch, match="api_key.txt"):
        eng.check_checkout(_cfg(_git(checkout, "rev-parse", "HEAD")).params)


def test_display_command_has_no_paths_and_passes_publish_checks():
    shown = Vllm(root=Path("/home/alex/qwen-serving")).display_command(_model(), _cfg(SHA))
    assert shown.startswith(f"CUDA_HOME={paths.CUDA_HOME} HOST=127.0.0.1 PORT=8080 MODEL=models/fast SPEC=dflash2 ")
    assert shown.endswith(" single-user/start_qwen.sh") and "DRAFT=models/draft" in shown
    publish.check_no_local_paths({"cmd": shown})
    publish.check_no_secrets({"cmd": shown})


@pytest.mark.parametrize("text", ["VLLM_API_KEY=abc", "--api-key abc", "Authorization: Bearer abcdef123456", "hf_" + "a" * 30])
def test_publish_refuses_credentials(text):
    with pytest.raises(publish.PublishError, match="credential"):
        publish.check_no_secrets({"cmd": text})


def test_publish_allows_words_that_merely_mention_keys():
    publish.check_no_secrets({"doc": "get_weather(api_key: str) — pass your API key; VLLM_API_KEY is unset"})


def test_config_hash_is_unchanged_and_hashes_the_artifacts():
    model, cfg = catalog.load_config(REF)
    assert catalog.config_hash(model, cfg) == "fe91aca6edc81062fb2d45bf5285ad6e57f83df75020cddc1b16805615d6bb76"
    other = model.model_copy(update={"artifacts": {**model.artifacts, "draft": "syvai/other@r"}})
    assert catalog.config_hash(model, cfg) != catalog.config_hash(other, cfg)


def test_patch_status_follows_supersedes_and_skips_retired(checkout):
    applied, missing = Vllm(root=checkout).patch_status()
    assert (applied, missing) == (3, [])
    (checkout / "venv/lib/python3.12/site-packages/vllm/a.py").write_text("x = 1\n")
    assert Vllm(root=checkout).patch_status() == (2, ["first.patch"])


def test_build_info_records_the_checkout(checkout):
    b = Vllm(root=checkout).build_info()
    assert b.engine == "vllm" and b.commit_sha == _git(checkout, "rev-parse", "--short=9", "HEAD")
    assert b.extra["launcher_commit"] == _git(checkout, "rev-parse", "HEAD") and b.extra["dirty"] is False
    assert b.extra["patches_applied"] == 3 and b.extra["patches_missing"] == []
    assert len(b.extra["patch_series_sha256"]) == 64


def test_the_engine_carries_its_boot_timeout_and_cache_busting_extras():
    vllm = get_engine("vllm")
    assert vllm.boot_timeout_s == 1500
    assert vllm.request_extras()["cache_salt"] != vllm.request_extras()["cache_salt"]


# -- the eval dialect --------------------------------------------------------------
def _dialect(tmp_path: Path, **params) -> VllmDialect:
    return VllmDialect(served_model=REF, weights_dir=tmp_path, params=_cfg(SHA, **params).params)


def test_the_prompt_is_counted_in_one_call_that_carries_tools_and_template_kwargs(tmp_path):
    """vLLM renders and counts in the same call, so what is counted is what the completion will see."""
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"count": 304, "max_model_len": 65536, "tokens": [1, 2]})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        n = _dialect(tmp_path).count_prompt(client, "http://x", {
            "model": "ignored", "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "chat_template_kwargs": {"enable_thinking": False}, "max_tokens": 99,
        })
    assert n == 304
    sent = seen[0]
    assert sent["model"] == REF and sent["add_generation_prompt"] is True
    assert sent["tools"] and sent["chat_template_kwargs"] == {"enable_thinking": False}
    assert "add_special_tokens" not in sent, "the chat path's default is what both sides must agree on"
    assert "max_tokens" not in sent


def test_each_task_attempt_gets_its_own_cache_scope(tmp_path):
    """vLLM's prefix cache is global: without a per-task salt one task is charged for another's prefill."""
    d = _dialect(tmp_path)
    assert d.cache_scope("demo#0") == d.cache_scope("demo#0")
    assert d.cache_scope("demo#0") != d.cache_scope("other#0"), "two tasks must not share a prefix"
    assert d.cache_scope("demo#0") != d.cache_scope("demo#1"), "a retry starts as cold as its budget claims"
    assert set(d.cache_scope("demo#0")) == {"cache_salt"}


def test_props_report_the_sampling_without_ever_naming_a_local_path(tmp_path):
    """/v1/models answers with the weights' path on disk, and a published run names files, never paths."""
    (tmp_path / "generation_config.json").write_text(json.dumps({"temperature": 1.0, "top_k": 20, "top_p": 0.95, "bos_token_id": 1}))
    card = {"id": REF, "max_model_len": 65536, "root": "/home/alex/qwen-serving/models/Qwen3.8-27B-W4A16-AutoRound-fast"}

    with httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [card]}))) as client:
        props = _dialect(tmp_path).props(client, "http://x")

    assert props["sampling"] == {"temperature": 1.0, "top_k": 20, "top_p": 0.95}, "only what steers generation"
    assert props["n_ctx"] == 65536 and props["served_model"] == REF
    assert props["chat_template_caps"] == {"supports_tools": True, "supports_tool_calls": True}
    publish.check_no_local_paths({"run": {"raw": {"props": props}}})


@pytest.mark.parametrize(("parallel", "expected"), [(1, {}), (4, {"parallel": 4})])
def test_serving_several_requests_at_once_needs_no_relaunch(parallel, expected, tmp_path):
    """vLLM already has slots, so a parallel eval runs on the same server."""
    cfg = _cfg(SHA, ctx=32768, max_seqs=8)
    launch, overrides = _dialect(tmp_path, ctx=32768, max_seqs=8).eval_launch(cfg, parallel)
    assert overrides == expected
    assert launch is cfg, "nothing to relaunch: the eval runs on the config that serves chat"


def test_more_requests_than_the_config_serves_is_refused(tmp_path):
    with pytest.raises(ValueError, match="max_seqs"):
        _dialect(tmp_path, max_seqs=8).eval_launch(_cfg(SHA, max_seqs=8), 16)


def _second_checkout(tmp_path: Path, like: Path) -> tuple[Path, str]:
    """Another launcher repo at its own commit, named the way checkout_for finds it: qwen-serving-<sha7>."""
    staging = tmp_path / "staging"
    subprocess.run(["cp", "-a", str(like), str(staging)], check=True)
    (staging / "single-user/start_qwen.sh").write_text("#!/bin/bash\n# the fork's launcher\n")
    _git(staging, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "fork")
    sha = _git(staging, "rev-parse", "HEAD")
    named = like.parent / f"qwen-serving-{sha[:7]}"
    staging.rename(named)
    return named, sha


def test_a_config_runs_from_its_own_commits_checkout(checkout, tmp_path, monkeypatch):
    from lab.engines.vllm import checkout_for

    monkeypatch.setattr(paths, "QWEN_SERVING", checkout)
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", False)
    hosted_sha = _git(checkout, "rev-parse", "HEAD")
    assert checkout_for(hosted_sha) == checkout, "no qwen-serving-<sha7>: the default checkout"
    assert checkout_for(None) == checkout and checkout_for("") == checkout
    named, sha = _second_checkout(tmp_path, checkout)
    assert checkout_for(sha) == named
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", True)
    assert checkout_for(sha) == checkout, "LAB_QWEN_SERVING pins one checkout for everything"


def test_the_hosted_stack_keeps_its_own_paths(tmp_path, checkout, monkeypatch):
    """~/qwen-serving is a symlink to ~/qwen-serving-<sha7>: the config at that commit still launches through the
    symlink, so the hosted command line stays byte for byte what it was."""
    from lab.engines.vllm import checkout_for

    sha = _git(checkout, "rev-parse", "HEAD")
    real = checkout.parent / f"qwen-serving-{sha[:7]}"
    checkout.rename(real)
    link = tmp_path / "qwen-serving"
    link.symlink_to(real)
    monkeypatch.setattr(paths, "QWEN_SERVING", link)
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", False)
    assert checkout_for(sha) == link
    argv = get_engine("vllm", _cfg(sha)).server_argv(_model(), _cfg(sha), host="127.0.0.1", port=8080)
    assert argv[-1] == str(link / "single-user/start_qwen.sh")


def test_get_engine_launches_a_pinned_commit_from_its_checkout(checkout, tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "QWEN_SERVING", checkout)
    monkeypatch.setattr(paths, "QWEN_SERVING_FROM_ENV", False)
    named, sha = _second_checkout(tmp_path, checkout)
    argv = get_engine("vllm", _cfg(sha)).server_argv(_model(), _cfg(sha), host="127.0.0.1", port=8080)
    env = dict(a.split("=", 1) for a in argv[3:-2])
    assert argv[-1] == str(named / "single-user/start_qwen.sh")
    assert env["DRAFT"] == str(named / "models/draft"), "the drafter comes from the launching checkout"
    assert env["MODEL"] == str(checkout / "models/fast"), "weights are the model's, wherever it launches from"
    hosted = get_engine("vllm", _cfg(_git(checkout, "rev-parse", "HEAD")))
    assert hosted.root == checkout
    with pytest.raises(CheckoutMismatch, match=f"qwen-serving-{'f' * 7}"):
        get_engine("vllm", _cfg("f" * 40)).check_checkout(_cfg("f" * 40).params)


@pytest.mark.parametrize(("url", "repo"), [
    ("https://github.com/someone/qwen38-27b-rtx3090", "someone/qwen38-27b-rtx3090"),
    ("git@github.com:someone/qwen38-27b-rtx3090.git", "someone/qwen38-27b-rtx3090"),
    ("https://github.com/syv-ai/qwen38-27b-rtx3090.git", "syv-ai/qwen38-27b-rtx3090"),
    (None, "syv-ai/qwen38-27b-rtx3090"),
])
def test_build_info_records_the_repo_the_checkout_came_from(checkout, url, repo):
    if url:
        _git(checkout, "remote", "add", "origin", url)
    assert Vllm(root=checkout).build_info().extra["launcher_repo"] == repo


def test_the_hosted_configs_identity_is_unchanged():
    """New launcher knobs reach a config only through params.env, so no existing config hash moves."""
    assert catalog.config_hash(*catalog.load_config(REF)) == "fe91aca6edc81062fb2d45bf5285ad6e57f83df75020cddc1b16805615d6bb76"
