"""Model/config catalog (git-tracked YAML).

catalog/bases/<base>.yaml
catalog/models/<model>/model.yaml
catalog/models/<model>/configs/<config>.yaml

A config is referenced as "<model>/<config>".
"""

import re
from pathlib import Path
from typing import Annotated, Any, ClassVar, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Discriminator, Field, Tag, field_validator, model_validator

from lab import paths
from lab.schema import BaseModelInfo, ModelInfo, canonical_hash

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Source(Strict):
    repo: str | None = None
    revision: str | None = None
    path: str | None = None  # explicit local path (may start with ~); overrides HF resolution


class BaseSpec(Strict):
    slug: str
    name: str
    family: str | None = None
    params_b: float | None = None
    active_params_b: float | None = None
    arch: Literal["dense", "moe"] = "dense"
    hf_repo: str | None = None


class ModelSpec(Strict):
    slug: str
    name: str
    base: str
    engine: Literal["vllm", "llama.cpp"] = "vllm"
    format: str = "safetensors"
    quant: str
    bpw: float | None = None
    source: Source
    #: Other pinned inputs the weights were built from (repo@revision, file hashes). Part of config_hash when set.
    artifacts: dict[str, str] | None = None
    notes: str | None = None


class VllmParams(Strict):
    """Knobs of the syv-ai launcher (single-user/start_qwen.sh), each rendered as its env var so launcher defaults never leak in."""

    launcher: str  # script path inside paths.QWEN_SERVING
    launcher_commit: str  # full SHA of that checkout; an upgrade means a new config slug
    ctx: int = 65536  # MAX_LEN; checked against the server's max_model_len after boot
    spec: str = "dflash2"  # SPEC
    ctx_profile: str = "fast"  # CTX
    prefix_cache: bool = True  # PREFIX_CACHE; off also passes --no-enable-prefix-caching, which vLLM otherwise enables
    kv_mem: int = 5583457484  # KV_MEM, bytes of KV pool
    max_seqs: int = 8  # MAX_SEQS
    gpu_util: float = 0.93  # GPU_UTIL
    dflash_tokens: int = 7  # DFLASH_TOKENS
    lookup: bool = True  # LOOKUP
    tools: bool = True  # TOOLS
    vision: bool = False  # VISION
    cudagraph_mode: str | None = None  # CUDAGRAPH_MODE; unset keeps the launcher's choice
    draft: str | None = None  # DRAFT, a directory inside the checkout
    load_format: str = "auto"
    env: dict[str, str] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)


class Adapter(Strict):
    """A LoRA adapter, identified the way weights are: where it is and what its bytes are."""

    path: str  # adapter directory; a relative path is relative to paths.ADAPTERS
    sha256: str  # of adapter_model.safetensors, checked before every launch


class ServeParams(Strict):
    """Plain `vllm serve` for any model, from the pinned checkout's venv. Every flag is rendered, so vLLM's
    defaults never leak in. Single-user: a few slots, because Open WebUI sends titles and tags beside the chat."""

    launcher_commit: str  # the qwen-serving checkout whose venv/bin/vllm runs this config
    ctx: int  # --max-model-len
    gpu_util: float  # --gpu-memory-utilization
    max_seqs: int = 4  # --max-num-seqs
    max_batched_tokens: int = 2048  # --max-num-batched-tokens
    prefix_cache: bool = True  # --enable-prefix-caching / --no-enable-prefix-caching
    dtype: str = "auto"
    kv_cache_dtype: str = "auto"
    load_format: str = "auto"
    reasoning_parser: str | None = None  # --reasoning-parser
    tool_parser: str | None = None  # --enable-auto-tool-choice --tool-call-parser
    #: OpenAI model id -> adapter. Each is served beside the base under its own id.
    lora: dict[str, Adapter] = Field(default_factory=dict)
    max_lora_rank: int = 16  # --max-lora-rank, rendered only with adapters
    env: dict[str, str] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)

    @field_validator("lora")
    @classmethod
    def _adapter_ids(cls, v: dict[str, Adapter]) -> dict[str, Adapter]:
        if bad := [n for n in v if not SLUG_RE.match(n)]:
            raise ValueError(f"adapter ids must match {SLUG_RE.pattern}: {bad}")
        return v

    @property
    def tools(self) -> bool:
        return self.tool_parser is not None


class ScriptParams(Strict):
    """A serving project's own start script, run from one pinned commit. The script picks the flags; `env` and
    `extra_args` add to them. Every path is relative, because a run publishes its params."""

    repo: str  # GitHub owner/name
    commit: str  # full SHA; an upgrade is a new checkout and a new config slug
    checkout: str  # directory name in the home directory; the script starts there
    script: str  # inside the checkout; takes PORT from the environment and server flags as arguments
    stamp: str  # inside the checkout; the file its installer leaves in the engine it patched
    weights_env: str  # the variable the script reads the weights directory from
    ctx_env: str  # the variable the script reads the context length from
    ctx: int
    env: dict[str, str] = Field(default_factory=dict)
    extra_args: list[str] = Field(default_factory=list)

    max_seqs: ClassVar[int] = 1  # both scripts are run with one request slot
    tools: ClassVar[bool] = True

    @model_validator(mode="after")
    def _env_leaves_the_labs_own_alone(self) -> "ScriptParams":
        if clash := sorted({"PORT", self.weights_env, self.ctx_env} & set(self.env)):
            raise ValueError(f"params.env may not set {', '.join(clash)}; the lab sets those")
        return self


def _launch_kind(v: Any) -> str:
    """`launcher`: the syv-ai Qwen3.8 script. `script`: another project's own. Neither: a plain `vllm serve`."""
    if isinstance(v, dict):
        return "stack" if "launcher" in v else "script" if "script" in v else "serve"
    return {VllmParams: "stack", ScriptParams: "script"}.get(type(v), "serve")


LaunchParams = Annotated[
    Annotated[VllmParams, Tag("stack")] | Annotated[ServeParams, Tag("serve")] | Annotated[ScriptParams, Tag("script")],
    Discriminator(_launch_kind),
]


class ConfigSpec(Strict):
    slug: str
    name: str
    notes: str | None = None
    params: LaunchParams
    #: Nothing reads it. The committed configs have it and their files are locked, so it still parses.
    eval_overrides: dict[str, Any] = Field(default_factory=dict, exclude=True)


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text()) or {}


def _dump_yaml(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(model.model_dump(mode="json", exclude_none=True), sort_keys=False))


# -- bases -------------------------------------------------------------------
def base_path(slug: str) -> Path:
    return paths.CATALOG / "bases" / f"{slug}.yaml"


def load_base(slug: str) -> BaseSpec:
    p = base_path(slug)
    if not p.is_file():
        raise KeyError(f"unknown base model {slug!r} (expected {p})")
    return BaseSpec.model_validate(_load_yaml(p))


# -- models ------------------------------------------------------------------
def model_dir(slug: str) -> Path:
    return paths.CATALOG / "models" / slug


def load_model(slug: str) -> ModelSpec:
    p = model_dir(slug) / "model.yaml"
    if not p.is_file():
        raise KeyError(f"unknown model {slug!r} (expected {p})")
    return ModelSpec.model_validate(_load_yaml(p))


def save_model(spec: ModelSpec) -> Path:
    p = model_dir(spec.slug) / "model.yaml"
    _dump_yaml(p, spec)
    return p


def list_models() -> list[ModelSpec]:
    root = paths.CATALOG / "models"
    if not root.is_dir():
        return []
    return [load_model(p.name) for p in sorted(root.iterdir()) if (p / "model.yaml").is_file()]


def resolve_model_path(spec: ModelSpec, download: bool = False) -> Path:
    """Local path to the weights directory."""
    src = spec.source
    if src.path:
        path = Path(src.path).expanduser()
        # vLLM weights live in the launcher checkout's models/, so a relative path is relative to that checkout.
        return path if path.is_absolute() else paths.QWEN_SERVING / path
    if not src.repo:
        raise ValueError(f"model {spec.slug} has neither source.path nor source.repo")
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo_id=src.repo, revision=src.revision, local_files_only=not download))


# -- configs -----------------------------------------------------------------
def config_path(model_slug: str, config_slug: str) -> Path:
    return model_dir(model_slug) / "configs" / f"{config_slug}.yaml"


def split_ref(ref: str) -> tuple[str, str]:
    if "/" not in ref:
        raise ValueError(f"config reference must be <model>/<config>, got {ref!r}")
    model_slug, config_slug = ref.split("/", 1)
    return model_slug, config_slug


def load_config(ref: str) -> tuple[ModelSpec, ConfigSpec]:
    model_slug, config_slug = split_ref(ref)
    model = load_model(model_slug)
    p = config_path(model_slug, config_slug)
    if not p.is_file():
        raise KeyError(f"unknown config {ref!r} (expected {p})")
    return model, ConfigSpec.model_validate(_load_yaml(p))


def save_config(model_slug: str, cfg: ConfigSpec) -> Path:
    p = config_path(model_slug, cfg.slug)
    _dump_yaml(p, cfg)
    return p


def list_configs(model_slug: str) -> list[ConfigSpec]:
    d = model_dir(model_slug) / "configs"
    if not d.is_dir():
        return []
    return [ConfigSpec.model_validate(_load_yaml(p)) for p in sorted(d.glob("*.yaml"))]


def config_hash(model: ModelSpec, cfg: ConfigSpec) -> str:
    """Identity of what was measured: weights (slug + revision) + every knob, adapters' sha256 included."""
    identity = {"model": model.slug, "revision": model.source.revision, "params": cfg.params.model_dump(mode="json")}
    if model.artifacts:
        identity["artifacts"] = model.artifacts
    return canonical_hash(identity)


# -- conversions to the publish contract --------------------------------------
def base_info(spec: BaseSpec) -> BaseModelInfo:
    return BaseModelInfo(**spec.model_dump())


def model_info(spec: ModelSpec, file_size_bytes: int | None) -> ModelInfo:
    return ModelInfo(
        slug=spec.slug,
        name=spec.name,
        base=spec.base,
        engine=spec.engine,
        format=spec.format,
        quant=spec.quant,
        bpw=spec.bpw,
        file_size_bytes=file_size_bytes,
        source_repo=spec.source.repo,
        source_revision=spec.source.revision,
        notes=spec.notes,
    )


def weights_size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
