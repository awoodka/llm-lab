import pytest

from lab import catalog, paths
from lab.catalog import ConfigSpec, ModelSpec, Source, VllmParams
from lab.gpu.lock import LockBusy, gpu_lock, is_locked


@pytest.fixture(autouse=True)
def tmp_lab(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CATALOG", tmp_path / "catalog")
    monkeypatch.setattr(paths, "STATE", tmp_path / "state")
    monkeypatch.setattr(paths, "GPU_LOCK", tmp_path / "state" / "gpu.lock")
    monkeypatch.setattr(paths, "GPU_LOCK_HOLDER", tmp_path / "state" / "gpu.lock.json")


def _model() -> ModelSpec:
    return ModelSpec(slug="m-w4a16", name="M W4A16", base="m", quant="W4A16", source=Source(repo="r/m", revision="abc"))


def _params(**kw) -> VllmParams:
    return VllmParams(launcher="single-user/start_qwen.sh", launcher_commit="a" * 40, **kw)


def test_config_hash_tracks_params_and_revision():
    m = _model()
    c1 = ConfigSpec(slug="a", name="a", params=_params())
    c2 = ConfigSpec(slug="b", name="b", params=_params())  # same params, different slug/name → same measurement identity
    c3 = ConfigSpec(slug="a", name="a", params=_params(ctx=32768))
    assert catalog.config_hash(m, c1) == catalog.config_hash(m, c2)
    assert catalog.config_hash(m, c1) != catalog.config_hash(m, c3)
    m2 = m.model_copy(update={"source": Source(repo="r/m", revision="def")})
    assert catalog.config_hash(m, c1) != catalog.config_hash(m2, c1)


def test_config_roundtrip():
    m = _model()
    catalog.save_model(m)
    catalog.save_config(m.slug, ConfigSpec(slug="32k", name="32k", params=_params(ctx=32768, max_seqs=2)))
    model, cfg = catalog.load_config(f"{m.slug}/32k")
    assert model == m and cfg.params.ctx == 32768 and cfg.params.max_seqs == 2


def test_unknown_param_rejected():
    with pytest.raises(ValueError):
        VllmParams.model_validate({"launcher": "s.sh", "launcher_commit": "a" * 40, "ctx_size": 4096})


def test_gpu_lock_is_exclusive():
    assert not is_locked()
    with gpu_lock("test"):
        assert is_locked()
        with pytest.raises(LockBusy):
            with gpu_lock("second"):
                pass
    assert not is_locked()
