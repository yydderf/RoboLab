#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate an MCS policy-traffic recording directory (``$MCS_RECORD_DIR/<vla>``).

    python scripts/inspect_recording.py <dir>/<vla> [--results output/<run>/]

Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import msgpack
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

FRAME_TYPES = {
    "i": int,
    "kind": str,
    "step": int,
    "t_send_ns": int,
    "t_recv_ns": int,
    "request": bytes,
    "response": bytes,
}
MANIFEST_KEYS = [
    "episode_id", "vla", "task", "seed", "success", "n_calls", "n_steps",
    "wall_start", "wall_end", "open_loop_horizon", "server", "transport",
]
SESSION_KEYS = ["vla", "server", "server_metadata", "robolab_commit", "robolab_dirty",
                "msgpack", "msgpack-numpy", "python", "hostname"]
EXPECTED_IMAGES = {
    "openpi-websocket-msgpack_numpy": {
        "observation/exterior_image_1_left": ((224, 224, 3), np.uint8),
        "observation/wrist_image_left": ((224, 224, 3), np.uint8),
    },
    "gr00t-zmq-msgpack": {
        "video.exterior_image_1_left": ((1, 1, 180, 320, 3), np.uint8),
        "video.wrist_image_left": ((1, 1, 180, 320, 3), np.uint8),
    },
}

errors: list[str] = []


def fail(msg: str) -> None:
    errors.append(msg)
    print(f"  FAIL: {msg}")


def decoder(transport: str):
    if transport == "openpi-websocket-msgpack_numpy":
        from openpi_client import msgpack_numpy

        return msgpack_numpy.unpackb
    if transport == "gr00t-zmq-msgpack":
        try:
            from gr00t.policy.server_client import MsgSerializer  # type: ignore
        except ImportError:
            from policies.gr00t.client import _MsgSerializer as MsgSerializer
        return MsgSerializer.from_bytes
    raise ValueError(f"unknown transport {transport!r}")


def describe(obj, prefix="", out=None):
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            describe(v, f"{prefix}{k if not isinstance(k, bytes) else k.decode()}.", out)
    elif isinstance(obj, (list, tuple)) and obj and isinstance(obj[0], (dict, np.ndarray)):
        for i, v in enumerate(obj):
            describe(v, f"{prefix}[{i}].", out)
    elif isinstance(obj, np.ndarray):
        out.append((prefix[:-1], f"ndarray shape={obj.shape} dtype={obj.dtype}"))
    else:
        r = repr(obj)
        out.append((prefix[:-1], f"{type(obj).__name__} {r[:70] + ('...' if len(r) > 70 else '')}"))
    return out


def pct(a: np.ndarray, q: float) -> float:
    return float(np.percentile(a, q)) / 1e6


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("vla_dir")
    ap.add_argument("--results", help="RoboLab output dir (containing episode_results.jsonl) of the same run")
    args = ap.parse_args()
    d = args.vla_dir.rstrip("/")

    # ---- session --------------------------------------------------------
    print(f"== {d}")
    with open(os.path.join(d, "session.json")) as f:
        session = json.load(f)
    missing = [k for k in SESSION_KEYS if k not in session]
    if missing:
        fail(f"session.json missing {missing}")
    print(f"session: vla={session.get('vla')} server={session.get('server')} "
          f"commit={str(session.get('robolab_commit'))[:10]} dirty={session.get('robolab_dirty')}")
    print(f"  server_metadata: {json.dumps(session.get('server_metadata'))[:200]}")
    if not os.path.exists(os.path.join(d, "robolab.patch")):
        fail("robolab.patch missing")

    # ---- manifest -------------------------------------------------------
    with open(os.path.join(d, "manifest.jsonl")) as f:
        manifest = [json.loads(line) for line in f if line.strip()]
    print(f"manifest: {len(manifest)} episodes")
    ids = [m["episode_id"] for m in manifest]
    if len(set(ids)) != len(ids):
        fail("duplicate episode_id in manifest")

    all_lat = []
    decoded_once = False
    print(f"\n{'episode_id':<52} {'calls':>5} {'steps':>5} {'succ':>5} {'med ms':>8} {'p99 ms':>8}  kinds")
    for m in manifest:
        mk = [k for k in MANIFEST_KEYS if k not in m]
        if mk:
            fail(f"{m.get('episode_id')}: manifest missing {mk}")
        if not isinstance(m.get("success"), bool):
            fail(f"{m['episode_id']}: success is not bool")
        path = os.path.join(d, "episodes", m["episode_id"] + ".msgpack")
        if not os.path.exists(path):
            fail(f"{m['episode_id']}: episode file missing")
            continue

        frames = []
        with open(path, "rb") as f:
            for frame in msgpack.Unpacker(f, raw=False, max_buffer_size=0):
                frames.append(frame)
        if len(frames) != m["n_calls"]:
            fail(f"{m['episode_id']}: {len(frames)} frames != n_calls {m['n_calls']}")

        prev_step = -1
        lat = []
        kinds: dict[str, int] = {}
        for idx, fr in enumerate(frames):
            if not isinstance(fr, dict) or set(fr) != set(FRAME_TYPES):
                fail(f"{m['episode_id']}[{idx}]: keys {sorted(fr) if isinstance(fr, dict) else type(fr)}")
                continue
            for k, t in FRAME_TYPES.items():
                if not isinstance(fr[k], t) or (t is int and isinstance(fr[k], bool)):
                    fail(f"{m['episode_id']}[{idx}]: {k} is {type(fr[k]).__name__}, want {t.__name__}")
            if fr["i"] != idx:
                fail(f"{m['episode_id']}[{idx}]: i={fr['i']}")
            if not fr["t_recv_ns"] > fr["t_send_ns"]:
                fail(f"{m['episode_id']}[{idx}]: t_recv_ns <= t_send_ns")
            if fr["step"] < prev_step:
                fail(f"{m['episode_id']}[{idx}]: step decreased {prev_step} -> {fr['step']}")
            if fr["step"] >= m["n_steps"]:
                fail(f"{m['episode_id']}[{idx}]: step {fr['step']} >= n_steps {m['n_steps']}")
            prev_step = fr["step"]
            lat.append(fr["t_recv_ns"] - fr["t_send_ns"])
            kinds[fr["kind"]] = kinds.get(fr["kind"], 0) + 1

        lat_a = np.array(lat, dtype=np.int64)
        all_lat.extend(lat)
        med = pct(lat_a, 50) if len(lat_a) else float("nan")
        p99 = pct(lat_a, 99) if len(lat_a) else float("nan")
        print(f"{m['episode_id']:<52} {m['n_calls']:>5} {m['n_steps']:>5} {str(m['success']):>5} "
              f"{med:>8.1f} {p99:>8.1f}  {kinds}")

        # ---- decode one request/response with the transport's decoder ----
        if not decoded_once and frames:
            decoded_once = True
            dec = decoder(m["transport"])
            req = dec(frames[0]["request"])
            resp = dec(frames[0]["response"])
            print(f"\n  decoded first frame of {m['episode_id']} with {m['transport']} decoder")
            print("  request:")
            for k, v in describe(req):
                print(f"    {k:<55} {v}")
            print("  response:")
            for k, v in describe(resp):
                print(f"    {k:<55} {v}")
            flat = req.get("data", {}).get("observation", req) if isinstance(req, dict) else {}
            for key, (shape, dtype) in EXPECTED_IMAGES[m["transport"]].items():
                img = flat.get(key)
                if not isinstance(img, np.ndarray) or img.shape != shape or img.dtype != dtype:
                    got = (img.shape, img.dtype) if isinstance(img, np.ndarray) else type(img).__name__
                    fail(f"image {key}: got {got}, want {shape} {np.dtype(dtype)}")
                else:
                    print(f"  OK image {key} {shape} {np.dtype(dtype)}")
            print()

    if all_lat:
        a = np.array(all_lat, dtype=np.int64)
        print(f"\nall episodes: {len(a)} calls, latency median {pct(a, 50):.1f} ms, p99 {pct(a, 99):.1f} ms")
    n_succ = sum(bool(m.get("success")) for m in manifest)
    print(f"success: {n_succ}/{len(manifest)}")

    # ---- cross-check with RoboLab results -------------------------------
    if args.results:
        res_path = os.path.join(args.results, "episode_results.jsonl")
        with open(res_path) as f:
            results = [json.loads(line) for line in f if line.strip()]
        by_task: dict[str, list] = {}
        for r in results:
            by_task.setdefault(r["env_name"], []).append(r)
        agree = 0
        for m in manifest:
            rs = by_task.get(m["task"], [])
            if len(rs) != 1:
                fail(f"{m['task']}: {len(rs)} entries in {res_path}, expected 1")
                continue
            if bool(rs[0]["success"]) != m["success"]:
                fail(f"{m['task']}: manifest success={m['success']} but RoboLab says {rs[0]['success']}")
            else:
                agree += 1
        print(f"RoboLab results cross-check ({res_path}): {agree}/{len(manifest)} agree")

    print(f"\n{'PASS' if not errors else f'FAILED ({len(errors)} errors)'}")
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
