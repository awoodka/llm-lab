import json
import time
from types import SimpleNamespace

import pytest

from lab import telemetry


class FakeNvml:
    """A card whose power and energy counter climb with every reading."""

    NVMLError = RuntimeError
    NVML_TEMPERATURE_GPU = NVML_CLOCK_GRAPHICS = nvmlMemory_v2 = 0

    def __init__(self):
        self.energy_mj = 5_000_000
        self.power = 100_000
        self.broken_readings = 0

    def nvmlInit(self): ...
    def nvmlDeviceGetHandleByIndex(self, i): ...
    def nvmlDeviceGetMemoryInfo(self, h, version=None):
        return SimpleNamespace(used=2**30)

    def nvmlDeviceGetTotalEnergyConsumption(self, h):
        self.energy_mj += 1000
        return self.energy_mj

    def nvmlDeviceGetPowerUsage(self, h):
        if self.broken_readings:
            self.broken_readings -= 1
            raise self.NVMLError("GPU is busy")
        self.power += 1000
        return self.power

    def nvmlDeviceGetTemperature(self, h, kind):
        return 60

    def nvmlDeviceGetUtilizationRates(self, h):
        return SimpleNamespace(gpu=90)

    def nvmlDeviceGetCurrentClocksEventReasons(self, h):
        return telemetry.POWER_CAP_BIT

    def nvmlDeviceGetClockInfo(self, h, kind):
        return 1700


@pytest.fixture
def nvml(monkeypatch):
    fake = FakeNvml()
    monkeypatch.setattr(telemetry, "pynvml", fake)
    return fake


def test_a_long_run_writes_each_sample_down_and_holds_none(nvml, tmp_path):
    path = tmp_path / "telemetry.jsonl"
    path.write_text('{"at": "from the sitting before a crash"}\n')
    with telemetry.Telemetry(interval_s=0.02, jsonl_path=path) as tel:
        time.sleep(0.1)
        assert len(path.read_text().splitlines()) > 2, "on disk while the run goes on"
        time.sleep(0.1)
    kept, *lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert kept == {"at": "from the sitting before a crash"}
    assert tel.samples == []
    last = lines[-1]
    assert time.time() - time.mktime(time.strptime(last["at"], "%Y-%m-%dT%H:%M:%SZ")) + time.timezone < 5
    assert last["energy_j"] > lines[0]["energy_j"] > 5000
    assert last["ram_available_mb"] > 0 and last["disk_free_mb"] > 0
    summary = tel.summary()
    assert summary["power_max_w"] == last["power_w"] == 100 + len(lines)
    assert summary["power_capped_frac"] == 1 and not summary["throttled"] and summary["vram_peak_mb"] == 1024


def test_a_short_run_keeps_its_samples_as_before(nvml):
    with telemetry.Telemetry(interval_s=0.02) as tel:
        time.sleep(0.1)
    assert len(tel.samples) > 2 and "energy_j" not in tel.samples[0]
    assert tel.summary()["power_max_w"] == max(s["power_w"] for s in tel.samples)
    assert len(tel.downsampled()) == 1, "one a second"


def test_a_bad_reading_costs_one_sample_not_the_rest_of_the_run(nvml):
    nvml.broken_readings = 2
    with telemetry.Telemetry(interval_s=0.02) as tel:
        time.sleep(0.2)
    assert len(tel.samples) > 2


def test_energy_is_the_difference_between_two_readings(nvml):
    tel = telemetry.Telemetry()
    before = tel.energy_j()
    nvml.energy_mj += 7_000_000
    assert tel.energy_j() - before == pytest.approx(7001)
