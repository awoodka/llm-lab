"""scripts/install-queue.sh on a throwaway repository, with uv, sudo and systemctl replaced."""

import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/install-queue.sh"
UV = """#!/bin/bash
mkdir -p .venv/bin && printf '#!/bin/bash\\nexit 0\\n' > .venv/bin/lab && chmod +x .venv/bin/lab
"""


@pytest.fixture
def machine(tmp_path):
    """`install(commit, *args)` runs the script. `original` holds two commits, `copy` is where the copy goes."""

    class Machine:
        original, copy, bin = tmp_path / "original", tmp_path / "copy", tmp_path / "bin"
        sudo_log = tmp_path / "sudo.log"

        def tool(self, name: str, text: str) -> None:
            (self.bin / name).write_text(text)
            (self.bin / name).chmod(0o755)

        def git(self, *args: str) -> str:
            return subprocess.run(["git", "-C", str(self.original), "-c", "user.name=t", "-c", "user.email=t@example.com", *args],
                                  check=True, capture_output=True, text=True).stdout.strip()

        def install(self, *args: str, queue: str = "tbench") -> subprocess.CompletedProcess:
            env = {"PATH": f"{self.bin}:/usr/bin:/bin", "HOME": str(tmp_path), "LAB_ORIGINAL": str(self.original), "LAB_COPY": str(self.copy)}
            return subprocess.run([str(SCRIPT), queue, *args], env=env, capture_output=True, text=True)

    m = Machine()
    m.bin.mkdir()
    m.tool("uv", UV)
    m.tool("sudo", f'#!/bin/bash\necho "$*" >> {m.sudo_log}\n')
    m.tool("systemctl", "#!/bin/bash\necho inactive; exit 3\n")
    (m.original / "lab/systemd").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(m.original)], check=True)
    (m.original / ".gitignore").write_text(".venv/\nlab/state/\nlab/runs/\nlab/settings.yaml\n")
    for version in ("one", "two"):
        (m.original / "lab/version").write_text(version)
        m.git("add", ".")
        m.git("commit", "-qm", version)
    (m.original / "lab/settings.yaml").write_text("token: x\n")
    return m


def test_the_copy_is_the_commit_and_shares_state_runs_and_settings(machine):
    done = machine.install("HEAD~1")
    assert done.returncode == 0, done.stderr
    assert (machine.copy / "lab/version").read_text() == "one"
    for shared in ("state", "runs", "settings.yaml"):
        assert (machine.copy / "lab" / shared).resolve() == machine.original / "lab" / shared
    sudo = machine.sudo_log.read_text()
    assert "lab-tbench.service /etc/systemd/system/lab-tbench.service" in sudo and "lab-tbench-failed.service" in sudo
    assert "systemctl enable lab-tbench.service" in sudo and "start" not in sudo and "--now" not in sudo


def test_running_it_again_converges_and_moves_to_another_commit(machine):
    machine.install("HEAD~1", "--copy-only")
    assert machine.install("HEAD~1", "--copy-only").returncode == 0
    done = machine.install("HEAD", "--copy-only")
    assert done.returncode == 0, done.stderr
    assert (machine.copy / "lab/version").read_text() == "two"
    assert not machine.sudo_log.exists(), "--copy-only installs no units"


def test_a_copy_in_use_or_changed_by_hand_is_not_touched(machine):
    machine.install("HEAD~1", "--copy-only")
    queue = subprocess.Popen(["flock", str(machine.original / "lab/state/tbench/lock"), "sleep", "30"])
    try:
        while subprocess.run(["flock", "-n", str(machine.original / "lab/state/tbench/lock"), "true"]).returncode == 0:
            pass
        refused = machine.install("HEAD", "--copy-only")
        assert refused.returncode == 1 and "a queue is running" in refused.stderr
    finally:
        subprocess.run(["pkill", "-P", str(queue.pid)])
        queue.wait()

    machine.tool("systemctl", "#!/bin/bash\necho activating; exit 3\n")
    assert "not stopped" in machine.install("HEAD", "--copy-only").stderr, "between a crash and its restart"

    machine.tool("systemctl", "#!/bin/bash\necho inactive; exit 3\n")
    (machine.copy / "lab/version").write_text("edited")
    assert "local changes" in machine.install("HEAD", "--copy-only").stderr
    assert (machine.copy / "lab/version").read_text() == "edited"


def test_an_unknown_commit_changes_nothing(machine):
    assert machine.install("nonsense").returncode == 1
    assert not machine.copy.exists()


def test_the_other_queue_has_its_own_lock_and_units(machine):
    done = machine.install("HEAD", queue="evals")
    assert done.returncode == 0, done.stderr
    sudo = machine.sudo_log.read_text()
    assert "systemctl enable lab-evals.service" in sudo and "lab-evals-failed.service" in sudo and "tbench" not in sudo
    assert (machine.original / "lab/state/evals/lock").exists()
    assert machine.install("HEAD", queue="nonsense").returncode == 1
