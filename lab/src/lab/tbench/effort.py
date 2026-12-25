"""Proof that a model is thinking at `xhigh`: the words its chat template writes, read back from a prompt the live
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
