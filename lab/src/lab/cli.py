import json
import os
import shlex
import signal
import subprocess
import sys
import time
from contextlib import suppress
from enum import Enum
from pathlib import Path

import httpx
import typer
import yaml

from lab import catalog, paths, store
from lab.catalog import ConfigSpec, ModelSpec, ScriptParams, VllmParams
from lab.engines.base import get_engine
from lab.gpu import hosted
from lab.gpu.lock import gpu_lock, is_locked, read_holder
from lab.gpu.power import PowerLimitTooHigh, check_power_limit, max_power_w

app = typer.Typer(no_args_is_help=True, help="Local LLM performance lab")
model_app = typer.Typer(no_args_is_help=True, help="Manage models (base model + quant)")
config_app = typer.Typer(no_args_is_help=True, help="Manage settings configs for a model")
runs_app = typer.Typer(no_args_is_help=True, help="Inspect local runs")
hosted_app = typer.Typer(no_args_is_help=True, help="Control the always-on hosted model")
gpu_app = typer.Typer(no_args_is_help=True, help="Run commands with the GPU to themselves")
tbench_app = typer.Typer(no_args_is_help=True, help="Run Terminal-Bench on several models, unattended")
evals_app = typer.Typer(no_args_is_help=True, help="Run any other benchmark on several models, unattended")
app.add_typer(model_app, name="model")
app.add_typer(config_app, name="config")
app.add_typer(runs_app, name="runs")
app.add_typer(hosted_app, name="hosted")
app.add_typer(gpu_app, name="gpu")
app.add_typer(tbench_app, name="tbench")
app.add_typer(evals_app, name="evals")

HOSTED_PORT = 8080
SERVE_PORT = 8081


def _cli_args() -> str:
    return shlex.join(["lab", *sys.argv[1:]])


def _fail(msg: str) -> None:
    typer.secho(msg, fg="red", err=True)
    raise typer.Exit(1)


def _check_power() -> None:
    """Refuse GPU work up front, before the lock or the hosted model are touched, when the power cap isn't in force."""
    try:
        check_power_limit()
    except PowerLimitTooHigh as e:
        _fail(str(e))


def _as_ctrl_c(signum: int, frame: object) -> None:
    signal.signal(signum, signal.SIG_IGN)  # a closing terminal can send SIGHUP twice, and once is enough
    raise KeyboardInterrupt


@app.callback()
def _startup(ctx: typer.Context) -> None:
    # Without it `systemctl --user` reaches nothing, and chat could be neither stopped nor started.
    os.environ.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if ctx.invoked_subcommand in ("tbench", "evals"):  # they have their own signals, and must not try the GPU lock it is about to take
        return
    # A model server runs in its own process group, so it outlives a lab that dies without stopping it, and chat could
    # not start again beside it.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        if signal.getsignal(sig) is signal.SIG_DFL:  # under `nohup` a closed terminal is ignored on purpose
            signal.signal(sig, _as_ctrl_c)
    hosted.recover_paused_hosted()


def _refuse_in_lab_mode() -> None:
    if mode := hosted.lab_mode():
        _fail(f"chat is off in lab mode ({mode['reason']}, since {mode['since']}); run `lab mode hosting` to bring it back")


# -- mode --------------------------------------------------------------------


class Mode(str, Enum):
    hosting = "hosting"
    lab = "lab"


MODE_REASON_MAX = 80  # the site's limit too (web/src/contract.ts)


@app.command("mode")
def mode_cmd(
    to: Mode | None = typer.Argument(None, help="Switch to this mode; omit to show the current one"),
    reason: str | None = typer.Option(None, help="Lab mode: why chat is off, shown on the site (e.g. training)"),
) -> None:
    """Hosting serves chat. Lab keeps chat off, through jobs, crashes and reboots, until `lab mode hosting`."""
    if to is Mode.lab:
        reason = " ".join((reason or "").split())
        if not reason or len(reason) > MODE_REASON_MAX:
            _fail(f"lab mode needs --reason, 1 to {MODE_REASON_MAX} characters; the site shows it as \"Chat is off: <reason>\"")
        mode = hosted.enter_lab_mode(reason)
        typer.echo(f"lab mode: {mode['reason']} (since {mode['since']}); chat is off until `lab mode hosting`")
    elif to is Mode.hosting:
        try:
            typer.echo(hosted.enter_hosting_mode())
        except RuntimeError as e:
            _fail(str(e))
    elif mode := hosted.lab_mode():
        typer.echo(f"lab: {mode['reason']} (since {mode['since']}); chat {'is running anyway' if hosted.hosted_active() else 'is off'}")
    else:
        typer.echo(f"hosting: chat {'is running' if hosted.hosted_active() else 'is not running'}")


# -- gpu ---------------------------------------------------------------------
def _run_on_gpu(argv: list[str], purpose: str, wait: bool) -> int:
    """Run a command with the GPU to itself. Nothing of its process group is left when chat comes back."""
    from lab.engines.process import ServerProcess

    with suppress(KeyboardInterrupt), hosted.exclusive_gpu(purpose, wait=wait, cool=False), ServerProcess(argv) as process:
        return process.wait()
    return 130


@gpu_app.command("run", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def gpu_run(
    ctx: typer.Context,
    label: str = typer.Option("manual", help="What the site names while chat is paused, e.g. qwen-serving/probe"),
    wait: bool = typer.Option(False, help="Queue behind a held GPU lock instead of failing"),
) -> None:
    """Run a command with the GPU to itself: chat pauses, the command runs in its own process group, chat resumes.

    Usage: lab gpu run --label x/y -- COMMAND ARGS... Ctrl-C or SIGTERM stops the command's whole group.
    """
    if not ctx.args:
        _fail("usage: lab gpu run [--label x/y] -- <command> [args...]")
    _check_power()
    raise typer.Exit(_run_on_gpu(ctx.args, f"serve {label}", wait))


# -- doctor ------------------------------------------------------------------
@app.command()
def doctor() -> None:
    """Check GPU, lock, hosted model, each model's checkout and weights, and disk."""
    import shutil

    from lab.snapshot import hardware_snapshot

    ok = True

    def line(good: bool, label: str, detail: str) -> None:
        nonlocal ok
        ok &= good
        typer.echo(f"{'✔' if good else '✘'} {label:<14} {detail}")

    hw = hardware_snapshot()
    cap = max_power_w()
    line(hw.power_limit_w <= cap + 0.5, "gpu",
         f"{hw.gpu_name} {hw.gpu_vram_mb} MiB, driver {hw.driver}, CUDA {hw.cuda}, limit {hw.power_limit_w:.0f} W (max {cap:.0f} W)")
    line(True, "host", f"{hw.cpu_model}, {hw.cpu_threads_visible} threads, {hw.ram_mb} MiB RAM")
    used = hosted.gpu_vram_used_mb()
    line(True, "vram", f"{used:.0f} MiB in use, {hosted.gpu_temp_c()} °C")
    line(not is_locked(), "gpu lock", f"held by {read_holder()}" if is_locked() else "free")
    state = hosted.hosted_state()
    line(True, "hosted", f"{'active' if hosted.hosted_active() else 'inactive'}; promoted={state['ref'] if state else None}")
    models = catalog.list_models()
    refs = [(m, c) for m in models for c in catalog.list_configs(m.slug)]
    _doctor_vllm(line, [(m, c) for m, c in refs if not isinstance(c.params, ScriptParams)])
    for m, c in refs:
        if isinstance(c.params, ScriptParams):
            _doctor_script(line, m, c)
    for m in models:
        weights = catalog.resolve_model_path(m)
        line(weights.is_dir(), "weights", f"{m.slug}: {weights}")
    # The first boot of a config JIT-compiles flashinfer kernels, so a toolkit the compiler can't use only
    # shows up as a failed promote 20 minutes later.
    header = paths.CUDA_HOME / "include/cuda_runtime.h"
    line(header.is_file() and (paths.CUDA_HOME / "bin/nvcc").is_file(), "cuda toolkit",
         f"{paths.CUDA_HOME}{'' if header.is_file() else ' — no include/cuda_runtime.h, flashinfer JIT would fail'}")
    memlock = subprocess.run(["systemctl", "--user", "show", hosted.UNIT, "-p", "LimitMEMLOCK", "--value"], capture_output=True, text=True).stdout.strip()
    events = dict(ln.split() for ln in Path("/sys/fs/cgroup/memory.events").read_text().splitlines())
    line(True, "memory", f"user-unit memlock {memlock or '?'} B; oom_kill events in this container: {events.get('oom_kill', '?')}")
    models_on_nvme = paths.MODELS == Path("/mnt/models")
    paths.MODELS.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(paths.MODELS).free / 2**30
    line(models_on_nvme, "models dir", f"{paths.MODELS} ({free:.0f} GiB free){'' if models_on_nvme else ' — NVMe not mounted yet'}")
    line(os.environ.get("HF_HOME", "").startswith(str(paths.MODELS)), "HF_HOME", os.environ.get("HF_HOME", "(unset → ~/.cache/huggingface)"))
    try:
        from lab.publish import settings

        web_url = settings()[0]
        httpx.get(web_url, timeout=5)  # any HTTP response means the site is reachable
        line(True, "web", web_url)
    except Exception as e:  # noqa: BLE001
        line(False, "web", str(e))
    raise typer.Exit(0 if ok else 1)


def _doctor_vllm(line, configs: list[tuple[ModelSpec, ConfigSpec]]) -> None:
    from lab.engines.vllm import Vllm, checkout_for

    # Each pinned commit runs from its own checkout (checkout_for): the hosted stack's, and any per-commit one.
    for pin in sorted({c.params.launcher_commit for _, c in configs}):
        eng = Vllm(root=checkout_for(pin))
        try:
            b = eng.build_info()
        except Exception as e:  # noqa: BLE001
            line(False, "vllm", f"{eng.root}: {e}")
            continue
        x = b.extra
        head = x["launcher_commit"] or ""
        pinned = head == pin
        line(bool(b.version) and pinned and not x["dirty"] and not x["patches_missing"], "vllm",
             f"{eng.root.name}: {b.version} at {head[:9]} ({'pinned' if pinned else 'NOT the pinned ' + pin[:9]}) "
             f"from {x['launcher_repo']}, {x['patches_applied']} patches"
             f"{', missing ' + ', '.join(x['patches_missing']) if x['patches_missing'] else ''}"
             f"{', DIRTY tree' if x['dirty'] else ''}; torch {x.get('torch')}")
        for m, c in configs:
            if c.params.launcher_commit == pin and isinstance(c.params, VllmParams) and c.params.draft:
                line((eng.root / c.params.draft).is_dir(), "vllm draft", f"{m.slug}/{c.slug}: {eng.root.name}/{c.params.draft}")
        line(not (eng.root / "api_key.txt").exists(), "vllm api key", f"{eng.root.name}: none (the lab never sends one)")


def _doctor_script(line, model: ModelSpec, cfg: ConfigSpec) -> None:
    engine = get_engine(model.engine, cfg)
    try:
        engine.check_checkout()
        b = engine.build_info()
        line(bool(b.version), model.engine, f"{model.slug}/{cfg.slug}: {cfg.params.checkout}, {model.engine} {b.version}")
    except Exception as e:  # noqa: BLE001
        line(False, model.engine, f"{model.slug}/{cfg.slug}: {e}")


# -- models ------------------------------------------------------------------
@model_app.command("ls")
def model_ls() -> None:
    for m in catalog.list_models():
        cfgs = ", ".join(c.slug for c in catalog.list_configs(m.slug)) or "-"
        typer.echo(f"{m.slug:<40} {m.engine:<10} {m.quant:<8} configs: {cfgs}")


# -- configs -----------------------------------------------------------------
def _set_dotted(data: dict, key: str, value: str) -> None:
    parts = key.split(".")
    if parts[0] not in ("params", "name", "notes"):
        parts = ["params", *parts]
    cur = data
    for p in parts[:-1]:
        cur = cur.setdefault(p, {})
    cur[parts[-1]] = yaml.safe_load(value)


@config_app.command("new")
def config_new(
    model: str,
    slug: str,
    name: str | None = typer.Option(None),
    from_: str | None = typer.Option(None, "--from", help="Copy an existing config slug of this model"),
    set_: list[str] = typer.Option([], "--set", help="key=value, e.g. ctx=32768, max_seqs=4"),
) -> None:
    """Create a settings config. Keys without a prefix go to params."""
    catalog.load_model(model)
    if catalog.config_path(model, slug).exists():
        _fail(f"config {model}/{slug} already exists; configs are immutable once benchmarked — pick a new slug")
    data = catalog.load_config(f"{model}/{from_}")[1].model_dump(mode="json") if from_ else {}
    data.update(slug=slug, name=name or slug)
    for kv in set_:
        k, _, v = kv.partition("=")
        _set_dotted(data, k.strip(), v.strip())
    cfg = ConfigSpec.model_validate(data)
    typer.echo(f"saved {catalog.save_config(model, cfg)}")


@config_app.command("show")
def config_show(ref: str, cmd: bool = typer.Option(False, "--cmd", help="Only print the launch command")) -> None:
    model, cfg = catalog.load_config(ref)
    engine = get_engine(model.engine, cfg)
    if not cmd:
        typer.echo(yaml.safe_dump(cfg.model_dump(mode="json", exclude_none=True), sort_keys=False))
        typer.echo(f"config_hash: {catalog.config_hash(model, cfg)}")
    typer.echo(shlex.join(engine.server_argv(model, cfg, host="127.0.0.1", port=SERVE_PORT)))


# -- serve / bench -----------------------------------------------------------
@app.command()
def serve(
    ref: str,
    port: int = typer.Option(SERVE_PORT),
    host: str = typer.Option("127.0.0.1", help="Use 0.0.0.0 to reach it from the tailnet while tinkering"),
    wait: bool = typer.Option(False),
) -> None:
    """Run a config interactively in the foreground (pauses the hosted model; Ctrl-C resumes it)."""
    model, cfg = catalog.load_config(ref)
    argv = get_engine(model.engine, cfg).server_argv(model, cfg, host=host, port=port)
    typer.echo(shlex.join(argv))
    _check_power()
    _run_on_gpu(argv, f"serve {ref}", wait)


@app.command()
def bench(
    ref: str,
    wait: bool = typer.Option(False, help="Queue behind a held GPU lock instead of failing"),
    keep_paused: bool = typer.Option(False, help="Leave the hosted model stopped afterwards"),
) -> None:
    """Run the chat speed benchmark against a config and store a local run (publish separately)."""
    from lab.bench.http_chat import run_http

    catalog.load_config(ref)
    _check_power()
    rd = run_http(ref, wait=wait, keep_paused=keep_paused, cli_args=_cli_args())
    _print_run(rd)
    typer.echo(f"\nrun saved: {rd.path}\npublish with: lab publish {rd.path.name}")


# -- unattended benchmarks ---------------------------------------------------
QUEUE_BUSY = 75  # EX_TEMPFAIL; the unit takes it for a clean end, since the queue that holds the lock does the work


@tbench_app.callback()
def _tbench() -> None:
    from lab.evals import state

    state.group = "tbench"


@evals_app.callback()
def _evals() -> None:
    from lab.evals import state

    state.group = "evals"


def _write_plan(bench: str, name: str, refs: list[str], rounds: int, tasks: str | None, trial: int = 0) -> None:
    from lab.evals import state
    from lab.evals.benches import BENCHES
    from lab.evals.records import Plan

    if bench not in BENCHES:
        _fail(f"no benchmark {bench!r}, only {', '.join(BENCHES)}")
    for ref in refs:
        catalog.load_config(ref)
    suite = BENCHES[bench].suite()
    if tasks:
        wanted = set(tasks.split(","))
        if unknown := wanted - {t.id for t in suite.tasks}:
            _fail(f"not in {suite.key}: {', '.join(sorted(unknown))}")
        suite = suite.model_copy(update={"tasks": tuple(t for t in suite.tasks if t.id in wanted)})
    if len(set(refs)) < len(refs):
        _fail("a model is named twice")
    try:
        home = state.write_plan(Plan(name=name, refs=tuple(refs), rounds=rounds, suite=suite, bench=bench, trial=trial))
    except state.StateError as e:
        _fail(str(e))
    typer.echo(f"{home}: {len(refs)} models, {rounds} rounds, {len(suite.tasks)} tasks\nstart it with: sudo systemctl start lab-{state.group}")


@tbench_app.command("plan")
def tbench_plan(
    name: str,
    refs: list[str],
    rounds: int = typer.Option(2, min=1),
    tasks: str | None = typer.Option(None, help="Comma-separated task ids, for a rehearsal (default: the whole suite)"),
) -> None:
    """Write a plan, which never changes, and make it the one that `run` and the service work on."""
    _write_plan("terminal-bench", name, refs, rounds, tasks)


@evals_app.command("plan")
def evals_plan(
    benchmark: str,
    name: str,
    refs: list[str],
    rounds: int = typer.Option(1, min=1),
    trial: int = typer.Option(10, min=0, help="Tasks every model does first. The queue stops there if they went badly"),
    tasks: str | None = typer.Option(None, help="Comma-separated task ids, for a rehearsal (default: the whole suite)"),
) -> None:
    """Write a plan, which never changes, and make it the one that `run` and the service work on."""
    _write_plan(benchmark, name, refs, rounds, tasks, trial)


@tbench_app.command("run")
@evals_app.command("run")
def queue_run(
    reopen: bool = typer.Option(False, help="Go on with a queue that has ended, for example because it gave up"),
) -> None:
    """Work through the current plan until it is done, then bring chat back. Safe to stop, kill and start again at any point.

    The current plan is the last one `plan` wrote or was given again. The service runs the same one.
    """
    from lab.evals import state
    from lab.evals.queue import run_queue

    try:
        code = run_queue(reopen=reopen)
    except state.QueueRunning as e:
        typer.secho(str(e), fg="red", err=True)
        code = QUEUE_BUSY
    except state.StateError as e:
        _fail(str(e))
    raise typer.Exit(code)


@tbench_app.command("reopen")
@evals_app.command("reopen")
def queue_reopen() -> None:
    """Let the service go on with a queue that has ended. After a failed trial this accepts the trial as it is."""
    from lab.evals import state
    from lab.evals.queue import reopen_queue

    try:
        reopened = reopen_queue()
    except state.StateError as e:
        _fail(str(e))
    if not reopened:
        _fail("the current queue has not ended")
    typer.echo(f"go on with: sudo systemctl start lab-{state.group}")


def _read_queue(name: str | None):
    from lab.evals import state

    try:
        home = state.plan_dir(name)
    except state.StateError as e:
        _fail(str(e))
    if home is None:
        _fail(f"nothing is planned (`lab {state.group} plan`)")
    return state.load_plan(home), state.read_events(home)


@tbench_app.command("status")
@evals_app.command("status")
def queue_status(name: str | None = typer.Argument(None)) -> None:
    """Where the queue stands. Reads files only, so it is safe at any time."""
    from lab.evals import state
    from lab.evals.report import status_text

    plan, events = _read_queue(name)
    typer.echo(status_text(plan, events, state.running_pid(plan.name)))
    if mode := hosted.lab_mode():
        typer.echo(f"\nthe site says: Chat is off: {mode['reason']}")


@tbench_app.command("report")
@evals_app.command("report")
def queue_report(name: str | None = typer.Argument(None)) -> None:
    """The ranking so far: tasks solved, tries that used up the limit and minutes per task."""
    from lab.evals.report import report_text

    typer.echo(report_text(*_read_queue(name)))


@tbench_app.command("finish")
@evals_app.command("finish")
def queue_finish(name: str | None = typer.Argument(None)) -> None:
    """Complete the run records of a queue that has ended, so that `lab publish` can send them. Publishes nothing."""
    from lab.evals import state
    from lab.evals.finish import NotFinished, finish

    plan, events = _read_queue(name)
    try:
        for rd in finish(plan, events, state.plan_dir(plan.name)):
            typer.echo(f"{rd.path.name}: ready\npublish with: lab publish {rd.path.name}")
    except NotFinished as e:
        _fail(str(e))


# -- runs --------------------------------------------------------------------
def _print_run(rd: store.RunDir) -> None:
    b = rd.load()
    r = b.run
    typer.echo(f"{rd.path.name}  id={r.id}  status={r.status}  {r.duration_s}s  throttled={r.throttled}")
    typer.echo(f"  {b.model.slug} / {b.config.slug}  engine {b.engine_build.engine}@{b.engine_build.commit_sha}")
    if r.error:
        typer.secho(f"  error: {r.error}", fg="red")
    for e in b.eval_results:
        typer.echo(f"  {e.task:<20} {e.value:>7.1%} ± {(e.stderr or 0):.1%}  n={e.n_tasks}  {e.subset_id}")
    for m in b.metrics:
        dims = f"p{m.n_prompt} g{m.n_gen} d{m.depth}"
        sd = f" ± {m.stddev:.2f}" if m.stddev is not None else ""
        typer.echo(f"  {m.key:<18} {dims:<18} {m.value:>10.2f}{sd} {m.unit}")


@runs_app.command("ls")
def runs_ls(unpublished: bool = typer.Option(False)) -> None:
    for rd in store.list_runs():
        b = rd.load()
        if unpublished and b.run.published_at:
            continue
        pub = "published" if b.run.published_at else "local"
        typer.echo(f"{rd.path.name:<70} {b.run.status:<7} {pub}")


@runs_app.command("show")
def runs_show(ref: str) -> None:
    _print_run(store.find_run(ref))


# -- publish -----------------------------------------------------------------
@app.command()
def publish(
    refs: list[str],
    dry_run: bool = typer.Option(False),
    replace: bool = typer.Option(False, help="Overwrite a published run whose content changed"),
) -> None:
    """Publish local runs to the showcase site."""
    from lab.publish import PublishError, publish as do_publish

    for ref in refs:
        rd = store.find_run(ref)
        try:
            typer.echo(f"{rd.path.name}: {json.dumps(do_publish(rd, dry_run=dry_run, replace=replace))}")
        except PublishError as e:
            _fail(f"{rd.path.name}: {e}")


@app.command()
def unpublish(ref: str) -> None:
    from lab.publish import unpublish as do_unpublish

    rd = store.find_run(ref)
    do_unpublish(rd)
    typer.echo(f"unpublished {rd.path.name}")


# -- hosted ------------------------------------------------------------------
UNIT_TEMPLATE = """[Unit]
Description=lab hosted LLM (promoted config)

[Service]
Type=simple
ExecStartPre=/usr/bin/flock -n {lock} true
ExecStartPre={python} -m lab.gpu.power
ExecStart={script}
Restart=on-failure
RestartSec=30
TimeoutStopSec=60
KillMode=mixed

[Install]
WantedBy=default.target
"""


def _install_unit() -> None:
    unit = Path.home() / ".config/systemd/user" / hosted.UNIT
    content = UNIT_TEMPLATE.format(lock=paths.GPU_LOCK, script=paths.HOSTED_SH, python=sys.executable)
    if not unit.is_file() or unit.read_text() != content:
        unit.parent.mkdir(parents=True, exist_ok=True)
        unit.write_text(content)
        subprocess.run(["systemctl", "--user", "daemon-reload"], check=True)
    subprocess.run(["systemctl", "--user", "enable", hosted.UNIT], check=True, capture_output=True)


def _rollback_promote(ref: str, previous: dict[Path, str], timeout_s: float, why: str) -> None:
    """End the unit's restart loop and bring back the model hosted before `ref`."""
    hosted.stop_hosted()
    why += f" (see: journalctl --user -u {hosted.UNIT} -n 50)"
    prev_ref = json.loads(previous.get(paths.HOSTED_JSON, "{}")).get("ref")
    if not prev_ref or prev_ref == ref:
        _fail(f"{why}, and there is no previous model to roll back to; the hosted model is stopped")
    for p, text in previous.items():
        p.write_text(text)
    if paths.HOSTED_SH in previous:
        paths.HOSTED_SH.chmod(0o755)
    hosted.report_starting(prev_ref)
    healthy = hosted.start_hosted(timeout_s=timeout_s)
    _fail(f"{why}; rolled back to {prev_ref}, which is {'healthy again' if healthy else 'NOT healthy either'}")


@app.command()
def promote(ref: str) -> None:
    """Make a config the always-on hosted model. If it never becomes healthy, the previous one comes back."""
    _refuse_in_lab_mode()
    model, cfg = catalog.load_config(ref)
    engine = get_engine(model.engine, cfg)
    argv = engine.server_argv(model, cfg, host="127.0.0.1", port=HOSTED_PORT)
    _check_power()
    previous = {p: p.read_text() for p in (paths.HOSTED_SH, paths.HOSTED_JSON) if p.is_file()}
    with gpu_lock(f"promote {ref}"):
        hosted.stop_hosted()
        paths.HOSTED_SH.write_text(f"#!/bin/sh\nexec {shlex.join(argv)}\n")
        paths.HOSTED_SH.chmod(0o755)
        state = {"ref": ref, "engine": model.engine, "config_hash": catalog.config_hash(model, cfg), "port": HOSTED_PORT,
                 "since": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        paths.HOSTED_JSON.write_text(json.dumps(state, indent=2))
        _install_unit()
        try:
            hosted.wait_gpu_idle()
            busy = None
        except hosted.GpuBusy as e:
            busy = str(e)
    if busy:  # after the lock, which the unit needs to start
        _rollback_promote(ref, previous, engine.boot_timeout_s, busy)
    typer.echo(f"starting {ref} on 127.0.0.1:{HOSTED_PORT} (allowing {engine.boot_timeout_s / 60:.0f} min to boot)…")
    hosted.report_starting(ref)
    if not hosted.start_hosted(timeout_s=engine.boot_timeout_s):
        _rollback_promote(ref, previous, engine.boot_timeout_s, f"{ref} failed to become healthy")
    typer.echo("healthy")
    try:
        from lab.publish import put_hosted, put_pause

        put_hosted(ref)
        put_pause(False)
    except Exception as e:  # noqa: BLE001
        typer.secho(f"note: site not updated ({e})", fg="yellow")


@hosted_app.command("status")
def hosted_status() -> None:
    typer.echo(json.dumps({"active": hosted.hosted_active(), "state": hosted.hosted_state(), "lock": read_holder(),
                           "lab_mode": hosted.lab_mode()}, indent=2))


@hosted_app.command("start")
def hosted_start() -> None:
    _refuse_in_lab_mode()
    if not hosted.start_hosted(wait_health=True):
        _fail("failed to start or not healthy")


@hosted_app.command("stop")
def hosted_stop() -> None:
    hosted.stop_hosted()


@hosted_app.command("recover")
def hosted_recover() -> None:
    """Restart the hosted model if the GPU job that paused it died without putting it back.

    A timer runs this, so a crashed benchmark never leaves chat down until someone notices. In lab mode it leaves
    chat off and repeats the lab-mode report, in case the site missed it.
    """
    typer.echo("restarted the hosted model" if hosted.recover_paused_hosted() else "nothing to recover")
    if mode := hosted.lab_mode():
        hosted.report_lab_mode(mode)
