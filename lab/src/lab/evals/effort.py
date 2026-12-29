"""How hard a model thinks. First, proof that it is at `xhigh`: the words its chat template writes, read back from a prompt the live
server built. Asking for `xhigh` proves nothing, since a server can drop a template argument without an error."""

from typing import Any

import httpx

from lab.catalog import ModelSpec

#: base model -> what its template writes at `xhigh` and at no other level.
MARKERS = {
    "qwen3.8-27b": "Reasoning effort is set to xhigh.",
    "qwen4-35b-a3b": "Reasoning effort is set to xhigh.",
    "muse-glimmer-1.5-30b": "Reasoning strength: 512.",
}
#: base model -> the template arguments for the least thinking it can do. Muse Glimmer has no "off". For the Qwens "low" is
#: not enough: told to stop thinking and answer, Qwen3.8 thought for another 12,000 tokens at it.
LEAST: dict[str, dict[str, Any]] = {
    "qwen3.8-27b": {"enable_thinking": False},
    "qwen4-35b-a3b": {"enable_thinking": False, "reasoning_effort": "off"},
    "muse-glimmer-1.5-30b": {"reasoning_effort": "low"},
}
MESSAGES = [{"role": "user", "content": "Say ok."}]


class EffortError(RuntimeError):
    pass


def check_xhigh(client: httpx.Client, upstream: str, model: ModelSpec) -> str:
    """The marker found in the prompt this server renders. Raises EffortError when it isn't there."""
    marker = MARKERS.get(model.base)
    if marker is None:
        raise EffortError(f"no known xhigh marker for {model.base}")

    def post(route: str, body: dict[str, Any]) -> dict[str, Any]:
        return client.post(f"{upstream}{route}", json=body).raise_for_status().json()

    try:
        if model.engine == "llama.cpp":
            prompt = post("/apply-template", {"messages": MESSAGES})["prompt"]
        else:
            tokens = post("/tokenize", {"messages": MESSAGES})["tokens"]
            prompt = post("/detokenize", {"tokens": tokens})["prompt"]
    except httpx.HTTPError as e:
        raise EffortError(f"{model.slug} did not render a prompt: {e}") from e
    if marker not in prompt:
        raise EffortError(f"{model.slug} is not thinking at xhigh: {marker!r} is not in {prompt[:300]!r}")
    return marker
