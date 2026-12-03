"""Filesystem layout. Override with LAB_ROOT / LAB_MODELS env vars."""

import os
from pathlib import Path

ROOT = Path(os.environ.get("LAB_ROOT", Path(__file__).resolve().parents[2]))
CATALOG = ROOT / "catalog"
SUBSETS = ROOT / "subsets"  # committed eval subsets: which task ids a benchmark is pinned to
RUNS = ROOT / "runs"
STATE = ROOT / "state"
GPU_LOCK = STATE / "gpu.lock"
GPU_LOCK_HOLDER = STATE / "gpu.lock.json"
HOSTED_SH = STATE / "hosted.sh"
HOSTED_JSON = STATE / "hosted.json"
LAB_MODE = STATE / "mode.json"  # present while in lab mode: chat stays off until `lab mode hosting`
SETTINGS = ROOT / "settings.yaml"


def _default_models_dir() -> Path:
    nvme = Path("/mnt/models")
    return nvme if nvme.is_dir() else Path.home() / ".cache" / "lab-models"


MODELS = Path(os.environ.get("LAB_MODELS", _default_models_dir()))
REFS = MODELS / "refs"
DATASETS = MODELS / "datasets"
#: Where Hugging Face downloads go when HF_HOME isn't exported; under MODELS, which is what `lab doctor` checks for.
HF_HOME = Path(os.environ.get("HF_HOME") or MODELS / "hf")
#: LoRA adapters a config serves; a config's relative adapter path is relative to this.
ADAPTERS = Path(os.environ.get("LAB_ADAPTERS", MODELS / "adapters"))

# flashinfer JIT-compiles kernels on the first boot of a config and finds the toolkit through CUDA_HOME, or
# else through `which nvcc`. /usr/bin/nvcc is a symlink and nvcc takes its root from the path it was called by,
# so through that symlink the root is /usr and cuda_runtime.h goes missing: always hand the engine the real root.
CUDA_HOME = Path(os.environ.get("LAB_CUDA_HOME", "/usr/local/cuda"))

# The syv-ai vLLM stack: a pinned clone with its own venv and models/. An upgrade is a new clone and a new symlink.
QWEN_SERVING = Path(os.environ.get("LAB_QWEN_SERVING", Path.home() / "qwen-serving"))
#: With LAB_QWEN_SERVING set, that one checkout serves every config. Otherwise a config whose pinned commit has
#: its own ~/qwen-serving-<sha7> checkout runs from there (lab.engines.vllm.checkout_for).
QWEN_SERVING_FROM_ENV = "LAB_QWEN_SERVING" in os.environ

# LiveBench v1, the capability benchmark: a pinned clone with its own venv, because its graders pull in litellm,
# spacy and friends. scripts/setup-livebench.sh builds it and exports the questions to LIVEBENCH_QUESTIONS.
LIVEBENCH = Path(os.environ.get("LAB_LIVEBENCH", Path.home() / "livebench-v1"))
LIVEBENCH_RELEASE = "2024-11-25"
LIVEBENCH_QUESTIONS = DATASETS / f"livebench-{LIVEBENCH_RELEASE}.jsonl"
