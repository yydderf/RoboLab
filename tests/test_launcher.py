# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the web launcher (launcher/): schema discovery, command building, jobs."""

import sys
import time

import pytest
from fastapi.testclient import TestClient

from launcher import jobs as jobs_mod
from launcher.app import create_app
from launcher.jobs import ConfigError, build_command
from launcher.schema import common_args, discover_policies


@pytest.fixture(autouse=True)
def _isolated_state(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs_mod, "STATE_DIR", tmp_path)
    monkeypatch.setattr(jobs_mod, "LOG_DIR", tmp_path / "logs")
    monkeypatch.setattr(jobs_mod, "JOBS_FILE", tmp_path / "jobs.json")
    monkeypatch.setattr(jobs_mod, "PRESETS_FILE", tmp_path / "presets.json")


def test_discovers_policy_flags_without_importing_run_py():
    pols = discover_policies()
    assert {"gr00t", "pi0_family"} <= set(pols)
    pi0 = {a.flag: a for a in pols["pi0_family"].args}
    assert pi0["--policy"].choices == ["pi0", "pi0_fast", "pi05", "paligemma", "paligemma_fast"]
    assert pi0["--remote-port"].default == 8000 and pi0["--remote-port"].kind == "int"
    assert {a.flag: a for a in pols["gr00t"].args}["--remote-port"].default == 5555
    volo = {a.flag: a for a in pols["volo"].args}
    assert "pi05" in volo["--policy"].choices  # resolved through [*PI0_VARIANTS] splat
    common = {a.flag: a for a in common_args()}
    assert common["--task"].kind == "list"
    assert common["--video-mode"].choices == ["all", "viewport", "sensor", "none"]
    assert common["--disable-subtask"].negate
    assert "--enable-subtask" not in common  # store_true with default True is a no-op


def test_build_command_orders_and_validates():
    built = build_command({
        "policy": "gr00t", "extra": "isaac51",
        "values": {"--remote-host": "10.0.15.2", "--open-loop-horizon": "8",
                   "--task": ["BananaInBowlTask", "AnimalsInBinTask"], "--headless": True,
                   "--video-mode": "none", "--output-folder-name": "workstation/gr00t"},
        "record_dir": "output/mcs/rec", "gpu": "1",
    })
    argv = built["argv"]
    assert argv[1:5] == ["run", "--extra", "isaac51", "python"]
    assert argv[5] == "policies/gr00t/run.py"
    i = argv.index("--task")
    assert argv[i + 1:i + 3] == ["BananaInBowlTask", "AnimalsInBinTask"]
    assert argv[argv.index("--open-loop-horizon") + 1] == "8"
    assert "--headless" in argv
    assert built["env"]["MCS_RECORD_DIR"].endswith("output/mcs/rec")
    assert built["env"]["CUDA_VISIBLE_DEVICES"] == "1" and built["device"] == "GPU 1"
    assert "--device" not in argv
    assert "CUDA_VISIBLE_DEVICES=1" in built["shell"]


@pytest.mark.parametrize("values", [
    {"--ws-ping-timeout": "3000"},          # pi0-only flag on gr00t
    {"--remote-port": "abc"},
    {"--video-mode": "bogus"},
    {"--remote-host": "--evil"},
    {"--output-folder-name": "../escape"},
    {"--output-folder-name": "/abs"},
])
def test_build_command_rejects(values):
    with pytest.raises(ConfigError):
        build_command({"policy": "gr00t", "values": values})


def test_default_output_folder_is_timestamped():
    built = build_command({"policy": "pi0_family", "values": {"--policy": "pi05"}})
    assert built["output_folder"].endswith("_pi05")


def test_job_lifecycle(monkeypatch):
    def fake_build(cfg):
        return {"argv": [sys.executable, "-c", "print('hello from job'); import sys; sys.exit(3)"],
                "env": {}, "output_folder": "x", "output_dir": "/nonexistent",
                "device": "GPU 0", "shell": "fake"}

    monkeypatch.setattr(jobs_mod, "build_command", fake_build)
    client = TestClient(create_app())
    job = client.post("/api/jobs", json={"config": {"policy": "gr00t"}, "label": "t"}).json()
    for _ in range(100):
        j = client.get(f"/api/jobs/{job['id']}").json()
        if j["status"] != "running":
            break
        time.sleep(0.05)
    assert j["status"] == "failed" and j["returncode"] == 3
    log = client.get(f"/api/jobs/{job['id']}/log").json()
    assert "hello from job" in log["text"]
    assert client.get(f"/api/jobs/{job['id']}/results").json()["episodes"] == []
    assert client.delete(f"/api/jobs/{job['id']}").status_code == 200
    assert client.get("/api/jobs").json() == []


def test_preview_and_presets():
    client = TestClient(create_app())
    r = client.post("/api/preview", json={"policy": "gr00t", "values": {"--remote-port": "x"}})
    assert r.status_code == 400
    r = client.post("/api/preview", json={"policy": "gr00t", "values": {}})
    assert r.status_code == 200 and r.json()["conflicts"] == []
    client.put("/api/presets/demo", json={"policy": "gr00t"})
    assert client.get("/api/presets").json() == {"demo": {"policy": "gr00t"}}
    client.delete("/api/presets/demo")
    assert client.get("/api/presets").json() == {}


def test_token_required_when_set():
    client = TestClient(create_app(token="s3cret"))
    assert client.get("/api/jobs").status_code == 401
    assert client.get("/api/jobs", headers={"x-launcher-token": "s3cret"}).status_code == 200
    r = client.get("/?token=s3cret", follow_redirects=False)
    assert r.status_code in (302, 307) and "robolab_launcher_token" in r.headers.get("set-cookie", "")
