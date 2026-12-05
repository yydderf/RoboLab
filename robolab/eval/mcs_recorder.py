# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Byte-exact recorder of policy-server traffic, for offline replay on the Orin.

Active only when ``MCS_RECORD_DIR`` is set; otherwise :func:`get_recorder`
returns ``None`` and every hook is a no-op. Layout::

    $MCS_RECORD_DIR/<vla>/
        manifest.jsonl              one JSON object per finished episode
        session.json                rewritten at each client session start
        episodes/<episode_id>.msgpack
        robolab.patch               ``git diff`` of RoboLab at recording time

Each episode file is a concatenation of msgpack maps, one per server call:
``i, kind, step, t_send_ns, t_recv_ns, request (bin), response (bin)``.

The transport object (openpi's websocket connection or GR00T's ZMQ REQ
socket) is replaced by a thin proxy that timestamps ``send``/``recv`` and
appends the frame to disk only after the reply has arrived.
"""

from __future__ import annotations

import base64
import datetime as _dt
import importlib.metadata
import json
import logging
import os
import platform
import socket as _socket
import subprocess
import sys
import time
from typing import Any

import msgpack
import numpy as np

logger = logging.getLogger(__name__)

ENV_VAR = "MCS_RECORD_DIR"
TRANSPORT_OPENPI = "openpi-websocket-msgpack_numpy"
TRANSPORT_GR00T = "gr00t-zmq-msgpack"

_REPO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_RECORDER: Recorder | None = None


def get_recorder() -> Recorder | None:
    """Return the process-wide recorder, or ``None`` when recording is off."""
    global _RECORDER
    root = os.environ.get(ENV_VAR)
    if not root:
        return None
    if _RECORDER is None:
        _RECORDER = Recorder(root)
    return _RECORDER


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------


def _utc_now() -> _dt.datetime:
    return _dt.datetime.now(_dt.timezone.utc)


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {(k.decode() if isinstance(k, bytes) else str(k)): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, bytes):
        try:
            return obj.decode("utf-8")
        except UnicodeDecodeError:
            return {"__bytes_b64__": base64.b64encode(obj).decode()}
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    return repr(obj)


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", "-C", _REPO_DIR, *args], capture_output=True, text=True, check=True
    ).stdout


def _robolab_patch() -> str:
    """``git diff HEAD`` plus untracked source files (the recorder itself is new)."""
    patch = _git("diff", "HEAD")
    untracked = _git("ls-files", "--others", "--exclude-standard", "--", "robolab", "policies", "scripts")
    for path in untracked.splitlines():
        out = subprocess.run(
            ["git", "-C", _REPO_DIR, "diff", "--no-index", "--", "/dev/null", path],
            capture_output=True, text=True,
        ).stdout
        patch += out
    return patch


# ----------------------------------------------------------------------------
# transport proxies
# ----------------------------------------------------------------------------


class _TransportProxy:
    """Forwards everything to the wrapped transport; intercepts send/recv."""

    def __init__(self, inner: Any, recorder: Recorder, kind_fn) -> None:
        object.__setattr__(self, "_inner", inner)
        object.__setattr__(self, "_rec", recorder)
        object.__setattr__(self, "_kind_fn", kind_fn)
        object.__setattr__(self, "_pending", None)

    def send(self, data, *args, **kwargs):
        request = bytes(data)
        kind = self._kind_fn(request)  # may refuse (token / kill) before anything is sent
        t_send = time.monotonic_ns()
        out = self._inner.send(data, *args, **kwargs)
        object.__setattr__(self, "_pending", (kind, request, t_send))
        return out

    def recv(self, *args, **kwargs):
        reply = self._inner.recv(*args, **kwargs)
        t_recv = time.monotonic_ns()
        pending = self._pending
        object.__setattr__(self, "_pending", None)
        if pending is not None:
            kind, request, t_send = pending
            response = reply.encode("utf-8") if isinstance(reply, str) else bytes(reply)
            self._rec._on_call(kind, request, response, t_send, t_recv)
        return reply

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __setattr__(self, name, value):
        setattr(self._inner, name, value)


def _gr00t_kind(request: bytes) -> str:
    msg = msgpack.unpackb(request, raw=False)
    if not isinstance(msg, dict):
        raise ValueError("GR00T request is not a msgpack map")
    if "api_token" in msg:
        raise RuntimeError(
            "GR00T request carries an api_token; refusing to record it. "
            "Run the policy server without a token for recording."
        )
    endpoint = msg.get("endpoint", "get_action")
    if endpoint == "kill":
        raise RuntimeError("refusing to record/send the 'kill' endpoint")
    return str(endpoint)


# ----------------------------------------------------------------------------
# recorder
# ----------------------------------------------------------------------------


class Recorder:
    def __init__(self, root: str) -> None:
        self.root = os.path.abspath(root)
        self.vla: str | None = None
        self.server: str | None = None
        self.transport: str | None = None
        self._ep: dict | None = None
        self._step = 0
        self._max_step = -1
        self._fh = None
        self._dropped = 0

    # ---- paths --------------------------------------------------------

    @property
    def vla_dir(self) -> str:
        return os.path.join(self.root, self.vla)

    # ---- sessions -----------------------------------------------------

    def _start_session(self, vla: str, server: str, transport: str, server_metadata: Any) -> None:
        if self.vla is not None and self.vla != vla:
            raise RuntimeError(f"one recorder per VLA per process (have {self.vla}, got {vla})")
        self.vla, self.server, self.transport = vla, server, transport
        os.makedirs(os.path.join(self.vla_dir, "episodes"), exist_ok=True)

        commit = _git("rev-parse", "HEAD").strip()
        dirty = bool(_git("status", "--porcelain", "--untracked-files=no").strip()) or bool(
            _git("ls-files", "--others", "--exclude-standard", "--", "robolab", "policies", "scripts").strip()
        )
        session = {
            "vla": vla,
            "server": server,
            "server_metadata": _json_safe(server_metadata),
            "robolab_commit": commit,
            "robolab_dirty": dirty,
            "transport": transport,
            "msgpack": _pkg_version("msgpack"),
            "msgpack-numpy": _pkg_version("msgpack-numpy"),
            "python": sys.version.split()[0],
            "hostname": _socket.gethostname(),
            "session_start": _utc_now().isoformat(),
        }
        if transport == TRANSPORT_OPENPI:
            session["openpi-client"] = _pkg_version("openpi-client")
        else:
            session["gr00t"] = _pkg_version("gr00t")  # None: RoboLab ships its own minimal client
            session["gr00t_client"] = "robolab policies/gr00t/client.py GR00TPolicyClient"
            session["pyzmq"] = _pkg_version("pyzmq")

        path = os.path.join(self.vla_dir, "session.json")
        if os.path.exists(path):
            with open(path) as f:
                prev = json.load(f)
            if prev.get("server_metadata") != session["server_metadata"] or prev.get("server") != server:
                logger.warning("[mcs_recorder] server metadata changed since previous session")
        with open(path, "w") as f:
            json.dump(session, f, indent=2)
        with open(os.path.join(self.vla_dir, "robolab.patch"), "w") as f:
            f.write(_robolab_patch())
        print(f"[mcs_recorder] recording {vla} traffic with {server} to {self.vla_dir}")

    def wrap_openpi(self, policy, *, vla: str, server: str):
        """Wrap an ``openpi_client.WebsocketClientPolicy`` (after connect)."""
        self._start_session(vla, server, TRANSPORT_OPENPI, policy.get_server_metadata())
        policy._ws = _TransportProxy(policy._ws, self, lambda _req: "infer")
        return policy

    def wrap_gr00t(self, client, *, vla: str = "gr00t"):
        """Wrap RoboLab's ``GR00TPolicyClient``: ping once for metadata, then proxy its socket."""
        from policies.gr00t.client import _MsgSerializer

        server = f"{client.host}:{client.port}"
        if client.api_token:
            raise RuntimeError("GR00T client has an api_token; refusing to record. Run the server without one.")
        client.socket.send(_MsgSerializer.to_bytes({"endpoint": "ping"}))
        ping_reply = _MsgSerializer.from_bytes(client.socket.recv())
        self._start_session(vla, server, TRANSPORT_GR00T, ping_reply)
        client.socket = _TransportProxy(client.socket, self, _gr00t_kind)
        return client

    # ---- episodes -----------------------------------------------------

    def begin_episode(self, *, task: str, seed: int, open_loop_horizon: int | None, num_envs: int = 1) -> None:
        if self.vla is None:
            raise RuntimeError("begin_episode before any client session was recorded")
        if num_envs != 1:
            raise RuntimeError("MCS recording supports --num-envs 1 only")
        if self._ep is not None:
            self.abort_episode()
        start = _utc_now()
        episode_id = f"{task}_{seed}_{start.strftime('%Y%m%dT%H%M%SZ')}"
        path = os.path.join(self.vla_dir, "episodes", episode_id + ".msgpack")
        self._ep = {
            "episode_id": episode_id,
            "task": task,
            "seed": int(seed),
            "wall_start": start.isoformat(),
            "open_loop_horizon": open_loop_horizon,
            "path": path,
            "n_calls": 0,
        }
        self._fh = open(path + ".partial", "wb")
        self._step = 0
        self._max_step = -1

    def set_step(self, step: int) -> None:
        self._step = int(step)
        self._max_step = max(self._max_step, self._step)

    def end_episode(self, *, success: bool) -> None:
        ep = self._ep
        if ep is None:
            return
        self._fh.close()
        self._fh = None
        os.replace(ep["path"] + ".partial", ep["path"])
        entry = {
            "episode_id": ep["episode_id"],
            "vla": self.vla,
            "task": ep["task"],
            "seed": ep["seed"],
            "success": bool(success),
            "n_calls": ep["n_calls"],
            "n_steps": self._max_step + 1,
            "wall_start": ep["wall_start"],
            "wall_end": _utc_now().isoformat(),
            "open_loop_horizon": ep["open_loop_horizon"],
            "server": self.server,
            "transport": self.transport,
        }
        with open(os.path.join(self.vla_dir, "manifest.jsonl"), "a") as f:
            f.write(json.dumps(entry) + "\n")
        self._ep = None
        print(f"[mcs_recorder] episode {entry['episode_id']}: {entry['n_calls']} calls, success={entry['success']}")

    def abort_episode(self) -> None:
        """Drop an unfinished episode (exception mid-run): no manifest entry."""
        if self._ep is None:
            return
        if self._fh is not None:
            self._fh.close()
            self._fh = None
        logger.warning("[mcs_recorder] aborting episode %s; kept as .partial", self._ep["episode_id"])
        self._ep = None

    # ---- frames -------------------------------------------------------

    def _on_call(self, kind: str, request: bytes, response: bytes, t_send: int, t_recv: int) -> None:
        if self._ep is None:
            self._dropped += 1
            logger.warning("[mcs_recorder] server call outside an episode not recorded (%d so far)", self._dropped)
            return
        frame = {
            "i": self._ep["n_calls"],
            "kind": kind,
            "step": self._step,
            "t_send_ns": t_send,
            "t_recv_ns": t_recv,
            "request": request,
            "response": response,
        }
        self._fh.write(msgpack.packb(frame, use_bin_type=True))
        self._ep["n_calls"] += 1
