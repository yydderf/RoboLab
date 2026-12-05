# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""FastAPI app: configure and launch RoboLab policy evaluations from a browser."""

from __future__ import annotations

import secrets
import socket
import subprocess
from dataclasses import asdict
from pathlib import Path

from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from launcher.jobs import (
    ConfigError,
    JobManager,
    build_command,
    delete_preset,
    load_presets,
    save_preset,
)
from launcher.schema import full_schema

STATIC = Path(__file__).parent / "static"
COOKIE = "robolab_launcher_token"


def _gpus() -> list[dict]:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    gpus = []
    for line in out.strip().splitlines():
        idx, name, used, total, util = [s.strip() for s in line.split(",")]
        gpus.append({"index": int(idx), "name": name, "mem_used": int(used),
                     "mem_total": int(total), "util": int(util)})
    return gpus


def create_app(token: str | None = None) -> FastAPI:
    """``token``: when set, every request needs it (query ``?token=`` once, then a cookie)."""
    app = FastAPI(title="RoboLab Launcher")
    jobs = JobManager()

    if token:
        @app.middleware("http")
        async def _auth(request: Request, call_next):
            given = request.query_params.get("token")
            if given and secrets.compare_digest(given, token):
                resp = RedirectResponse(request.url.path) if request.method == "GET" else await call_next(request)
                resp.set_cookie(COOKIE, token, httponly=True, samesite="strict")
                return resp
            cookie = request.cookies.get(COOKIE) or request.headers.get("x-launcher-token") or ""
            if not secrets.compare_digest(cookie, token):
                return JSONResponse({"detail": "open the URL with ?token=... printed by the launcher"},
                                    status_code=401)
            return await call_next(request)

    def _job(job_id: str):
        if job_id not in jobs.jobs:
            raise HTTPException(404, f"no job {job_id}")
        return job_id

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/schema")
    def schema():
        s = full_schema()
        s["gpus"] = _gpus()
        return s

    @app.get("/api/gpus")
    def gpus():
        return _gpus()

    @app.post("/api/preview")
    def preview(cfg: dict = Body(...)):
        try:
            built = build_command(cfg)
        except ConfigError as e:
            raise HTTPException(400, str(e)) from None
        built["conflicts"] = [j.id for j in jobs.running_on(built["device"])]
        return built

    @app.get("/api/check")
    def check(host: str, port: int):
        try:
            with socket.create_connection((host, port), timeout=2):
                return {"ok": True, "detail": "listening"}
        except ConnectionRefusedError:
            return {"ok": False, "detail": "connection refused (host up, nothing listening)"}
        except socket.timeout:
            return {"ok": False, "detail": "timed out"}
        except OSError as e:
            return {"ok": False, "detail": str(e)}

    @app.get("/api/jobs")
    def list_jobs():
        return sorted((asdict(j) for j in jobs.jobs.values()), key=lambda j: j["started"], reverse=True)

    @app.post("/api/jobs")
    def start_job(payload: dict = Body(...)):
        cfg = payload.get("config") or {}
        try:
            built = build_command(cfg)
            busy = jobs.running_on(built["device"])
            if busy and not payload.get("force"):
                raise HTTPException(409, f"{built['device']} is already used by running job {busy[0].id}")
            job = jobs.start(cfg, label=payload.get("label") or "")
        except ConfigError as e:
            raise HTTPException(400, str(e)) from None
        return asdict(job)

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        return asdict(jobs.jobs[_job(job_id)])

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: str):
        return asdict(jobs.stop(_job(job_id)))

    @app.delete("/api/jobs/{job_id}")
    def delete_job(job_id: str):
        try:
            jobs.delete(_job(job_id))
        except ConfigError as e:
            raise HTTPException(400, str(e)) from None
        return {"ok": True}

    @app.get("/api/jobs/{job_id}/log")
    def job_log(job_id: str, offset: int = 0):
        return jobs.read_log(_job(job_id), offset)

    @app.get("/api/jobs/{job_id}/results")
    def job_results(job_id: str):
        return jobs.results(_job(job_id))

    @app.get("/api/presets")
    def presets():
        return load_presets()

    @app.put("/api/presets/{name}")
    def put_preset(name: str, cfg: dict = Body(...)):
        return save_preset(name, cfg)

    @app.delete("/api/presets/{name}")
    def del_preset(name: str):
        return delete_preset(name)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    app.state.jobs = jobs
    return app
