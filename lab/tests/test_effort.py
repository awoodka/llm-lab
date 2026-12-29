import json

import httpx
import pytest

from lab import catalog
from lab.evals.effort import LEAST, MARKERS, EffortError, check_xhigh

QWENS = ["qwen3.8-27b-w4a16-autoround-fast", "qwen4-35b-a3b-nvfp4-hyperqwen"]
GLIMMER = "glimmer-1.5-30b-int4-turbo"


def _vllm(system: str) -> httpx.Client:
    """/tokenize renders the messages through the template, /detokenize gives the text back."""

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        if req.url.path == "/tokenize":
            assert body["messages"][0]["role"] == "user"
            return httpx.Response(200, json={"tokens": [ord(c) for c in f"<|im_start|>system\n{system}<|im_end|>"]})
        assert req.url.path == "/detokenize"
        return httpx.Response(200, json={"prompt": "".join(map(chr, body["tokens"]))})

    return httpx.Client(transport=httpx.MockTransport(handler))


def _llama(system: str) -> httpx.Client:
    def handler(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/apply-template"
        return httpx.Response(200, json={"prompt": f"<|start|>system<|message|>{system}<|eot|>"})

    return httpx.Client(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("slug", QWENS)
def test_a_qwen_passes_only_at_xhigh(slug):
    model = catalog.load_model(slug)
    marker = "Reasoning effort is set to xhigh."
    assert check_xhigh(_vllm(f"{marker} Please think carefully"), "http://x", model) == marker
    with pytest.raises(EffortError, match="set to high"):
        check_xhigh(_vllm("Reasoning effort is set to high."), "http://x", model)


def test_every_model_that_can_be_checked_can_also_be_told_to_stop_thinking():
    assert LEAST.keys() == MARKERS.keys()


def test_glimmer_passes_only_at_xhigh():
    model = catalog.load_model(GLIMMER)
    assert check_xhigh(_llama("Reasoning strength: 512."), "http://x", model) == "Reasoning strength: 512."
    with pytest.raises(EffortError, match="strength: 256"):
        check_xhigh(_llama("Reasoning strength: 256."), "http://x", model)


def test_an_unknown_model_or_a_silent_server_is_not_a_pass():
    model = catalog.load_model(GLIMMER)
    with pytest.raises(EffortError, match="no known xhigh marker"):
        check_xhigh(_llama("Reasoning strength: 512."), "http://x", model.model_copy(update={"base": "other"}))
    down = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(503)))
    with pytest.raises(EffortError, match="did not render"):
        check_xhigh(down, "http://x", model)
