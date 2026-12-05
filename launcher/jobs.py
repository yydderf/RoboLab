# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Command building and background process management for the launcher."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from launcher.schema import APP_ARGS, REPO_DIR, common_args, discover_policies, isaac_extras

OUTPUT_DIR = REPO_DIR / "output"
STATE_DIR = OUTPUT_DIR / "launcher"
LOG_DIR = STATE_DIR / "logs"
JOBS_FILE = STATE_DIR / "jobs.json"
PRESETS_FILE = STATE_DIR / "presets.json"

LOG_CHUNK = 256 * 1024


class ConfigError(ValueError):
    pass


# ----------------------------------------------------------------------------
# command building
# ----------------------------------------------------------------------------


def _convert(arg: dict, raw) -> list[str]:
    """Return the argv tokens for one flag, or [] when it should be omitted."""
    kind, flag = arg["kind"], arg["flag"]
    if kind == "bool":
        return [flag] if raw is True else []
    if raw is None or (isinstance(raw, str) and raw.strip() == ""):
        return []
    if kind == "list":
        items = raw if isinstance(raw, list) else str(raw).replace(",", " ").split()
        items = [str(i).strip() for i in items if str(i).strip()]
        for i in items:
            if i.startswith("-"):
                raise ConfigError(f"{flag}: value {i!r} may not start with '-'")
        return [flag, *items] if items else []
    value = str(raw).strip()
    if kind == "int":
        try:
            value = str(int(value))
        except ValueError:
            raise ConfigError(f"{flag}: {raw!r} is not an integer") from None
    elif kind == "float":
        try:
            value = repr(float(value))
        except ValueError:
            raise ConfigError(f"{flag}: {raw!r} is not a number") from None
    elif kind == "choice":
        if value not in arg["choices"]:
            raise ConfigError(f"{flag}: {value!r} not in {arg['choices']}")
    elif value.startswith("-"):
        raise ConfigError(f"{flag}: value may not start with '-'")
    return [flag, value]


def default_output_folder(policy: str) -> str:
    # Same shape as robolab.constants.get_timestamp() + f"_{policy}".
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S") + f"_{policy}"


def build_command(cfg: dict) -> dict:
    """Validate a launcher config and return ``{argv, env, output_folder, ...}``.

    ``cfg``: ``{policy, extra, values: {flag: value}, extra_args, record_dir}``.
    Only flags the chosen script actually defines are accepted.
    """
    policies = discover_policies()
    name = cfg.get("policy")
    if name not in policies:
        raise ConfigError(f"unknown policy {name!r}")
    policy = policies[name]
    extra = cfg.get("extra") or "isaac51"
    if extra not in isaac_extras():
        raise ConfigError(f"unknown extra {extra!r}")

    known = {a.flag: asdict(a) for a in policy.args}
    known.update({a.flag: asdict(a) for a in common_args()})
    known.update({a["flag"]: a for a in APP_ARGS})
    values = dict(cfg.get("values") or {})
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ConfigError(f"flags not accepted by {policy.script}: {unknown}")

    out_name = str(values.get("--output-folder-name") or "").strip()
    if not out_name:
        out_name = default_output_folder(values.get("--policy") or name)
    p = Path(out_name)
    if p.is_absolute() or ".." in p.parts:
        raise ConfigError("--output-folder-name must be a relative path under output/ without '..'")
    values["--output-folder-name"] = out_name

    argv: list[str] = []
    for flag, arg in known.items():
        if flag in values:
            argv += _convert(arg, values[flag])

    extra_args = shlex.split(cfg.get("extra_args") or "")
    uv = shutil.which("uv") or "uv"
    cmd = [uv, "run", "--extra", extra, "python", policy.script, *argv, *extra_args]

    env: dict[str, str] = {}
    gpu = str(cfg.get("gpu") if cfg.get("gpu") is not None else "").strip()
    if gpu:
        if not gpu.isdigit():
            raise ConfigError(f"gpu must be a GPU index, got {gpu!r}")
        env["CUDA_VISIBLE_DEVICES"] = gpu
    record_dir = str(cfg.get("record_dir") or "").strip()
    if record_dir:
        rp = Path(record_dir).expanduser()
        env["MCS_RECORD_DIR"] = str(rp if rp.is_absolute() else (REPO_DIR / rp))
    return {
        "argv": cmd,
        "env": env,
        "output_folder": out_name,
        "output_dir": str(OUTPUT_DIR / out_name),
        "device": f"GPU {gpu}" if gpu else "GPU (default)",
        "shell": " ".join(
            [*(f"{k}={shlex.quote(v)}" for k, v in env.items()), "uv", *(shlex.quote(c) for c in cmd[1:])]
        ),
    }


# ----------------------------------------------------------------------------
# jobs
# ----------------------------------------------------------------------------


@dataclass
class Job:
    id: str
    label: str
    policy: str
    argv: list[str]
    shell: str
    env: dict
    output_folder: str
    output_dir: str
    device: str
    config: dict
    log: str
    pid: int | None = None
    status: str = "starting"        # running | exited | failed | stopped | lost
    returncode: int | None = None
    started: float = field(default_factory=time.time)
    ended: float | None = None
    stop_requested: bool = False


def _pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # guard against pid reuse
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        return b"run.py" in cmdline or b"uv" in cmdline
    except OSError:
        return True


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._procs: dict[str, subprocess.Popen] = {}
        self.jobs: dict[str, Job] = {}
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self._load()
        threading.Thread(target=self._watch_detached, daemon=True).start()

    # ---- persistence --------------------------------------------------

    def _load(self) -> None:
        if not JOBS_FILE.exists():
            return
        try:
            for d in json.loads(JOBS_FILE.read_text()):
                job = Job(**d)
                self.jobs[job.id] = job
        except (OSError, json.JSONDecodeError, TypeError):
            return

    def _save(self) -> None:
        tmp = JOBS_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps([asdict(j) for j in self.jobs.values()], indent=1))
        tmp.replace(JOBS_FILE)

    # ---- lifecycle ----------------------------------------------------

    def running_on(self, device: str) -> list[Job]:
        """Running jobs that share a GPU with ``device`` (the default sees all GPUs)."""
        default = "GPU (default)"
        return [j for j in self.jobs.values() if j.status == "running"
                and (j.device == device or default in (j.device, device))]

    def start(self, cfg: dict, *, label: str = "") -> Job:
        built = build_command(cfg)
        job_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        log_path = LOG_DIR / f"{job_id}.log"
        job = Job(
            id=job_id, label=label or cfg.get("policy", ""), policy=cfg["policy"],
            argv=built["argv"], shell=built["shell"], env=built["env"],
            output_folder=built["output_folder"], output_dir=built["output_dir"],
            device=built["device"], config=cfg, log=str(log_path),
        )
        env = {k: v for k, v in os.environ.items() if k not in ("MCS_RECORD_DIR", "CUDA_VISIBLE_DEVICES")}
        env.update(built["env"])
        env["PYTHONUNBUFFERED"] = "1"
        with open(log_path, "wb") as log:
            log.write(f"[launcher] {built['shell']}\n[launcher] cwd={REPO_DIR}\n\n".encode())
            log.flush()
            proc = subprocess.Popen(
                built["argv"], cwd=REPO_DIR, env=env, stdin=subprocess.DEVNULL,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
            )
        job.pid, job.status = proc.pid, "running"
        with self._lock:
            self.jobs[job_id] = job
            self._procs[job_id] = proc
            self._save()
        threading.Thread(target=self._wait, args=(job_id, proc), daemon=True).start()
        return job

    def _finish(self, job: Job, rc: int | None) -> None:
        job.returncode = rc
        job.ended = time.time()
        if job.stop_requested:
            job.status = "stopped"
        elif rc is None:
            job.status = "lost"
        else:
            job.status = "exited" if rc == 0 else "failed"
        with open(job.log, "ab") as log:
            log.write(f"\n[launcher] {job.status} (returncode={rc})\n".encode())

    def _wait(self, job_id: str, proc: subprocess.Popen) -> None:
        rc = proc.wait()
        with self._lock:
            self._procs.pop(job_id, None)
            self._finish(self.jobs[job_id], rc)
            self._save()

    def _watch_detached(self) -> None:
        """Jobs left running by a previous launcher process: poll until they exit."""
        while True:
            with self._lock:
                changed = False
                for job in self.jobs.values():
                    if job.status == "running" and job.id not in self._procs and not _pid_alive(job.pid):
                        self._finish(job, None)
                        changed = True
                if changed:
                    self._save()
            time.sleep(5)

    def stop(self, job_id: str) -> Job:
        job = self.jobs[job_id]
        if job.status != "running":
            return job
        job.stop_requested = True
        self._save()
        threading.Thread(target=self._escalate, args=(job,), daemon=True).start()
        return job

    def _escalate(self, job: Job) -> None:
        # Isaac Sim often ignores the first signal while shutting down; escalate.
        for sig, wait in ((signal.SIGINT, 15), (signal.SIGTERM, 15), (signal.SIGKILL, 0)):
            try:
                os.killpg(job.pid, sig)
            except ProcessLookupError:
                return
            deadline = time.time() + wait
            while time.time() < deadline:
                if not _pid_alive(job.pid):
                    return
                time.sleep(0.5)

    def delete(self, job_id: str) -> None:
        with self._lock:
            job = self.jobs.get(job_id)
            if job is None or job.status == "running":
                raise ConfigError("cannot delete a running job")
            del self.jobs[job_id]
            self._save()
        Path(job.log).unlink(missing_ok=True)

    # ---- inspection ---------------------------------------------------

    def read_log(self, job_id: str, offset: int) -> dict:
        path = Path(self.jobs[job_id].log)
        size = path.stat().st_size if path.exists() else 0
        truncated = False
        if offset < 0 or offset > size:
            offset = 0
        if size - offset > LOG_CHUNK:
            offset, truncated = size - LOG_CHUNK, True
        with open(path, "rb") as f:
            f.seek(offset)
            data = f.read(size - offset)
        return {"text": data.decode("utf-8", "replace"), "offset": offset + len(data), "truncated": truncated}

    def results(self, job_id: str) -> dict:
        job = self.jobs[job_id]
        episodes = []
        res = Path(job.output_dir) / "episode_results.jsonl"
        if res.exists():
            for line in res.read_text().splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                episodes.append({
                    "task": r.get("env_name"), "run": r.get("run"), "env_id": r.get("env_id"),
                    "success": r.get("success"), "steps": r.get("episode_step"),
                    "score": r.get("score"), "instruction": r.get("instruction"),
                })
        recordings = {}
        rec_root = job.env.get("MCS_RECORD_DIR")
        if rec_root:
            for manifest in Path(rec_root).glob("*/manifest.jsonl"):
                lines = [ln for ln in manifest.read_text().splitlines() if ln.strip()]
                recordings[manifest.parent.name] = len(lines)
        return {"episodes": episodes, "recordings": recordings, "output_dir": job.output_dir}


# ----------------------------------------------------------------------------
# presets
# ----------------------------------------------------------------------------


def load_presets() -> dict:
    try:
        return json.loads(PRESETS_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_preset(name: str, cfg: dict) -> dict:
    presets = load_presets()
    presets[name] = cfg
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    PRESETS_FILE.write_text(json.dumps(presets, indent=1))
    return presets


def delete_preset(name: str) -> dict:
    presets = load_presets()
    presets.pop(name, None)
    PRESETS_FILE.write_text(json.dumps(presets, indent=1))
    return presets
