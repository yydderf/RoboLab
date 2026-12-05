# Task: record RoboLab policy requests for Orin replay

You are working on the x86 simulation host, in (or next to) a RoboLab checkout. Read this whole file before changing anything.

## Context

We are studying memory-bandwidth contention on a Jetson AGX Orin. The Orin runs VLA policy servers (π0.5 via openpi, GR00T N1.7) next to camera, lidar and control workloads. To make every Orin experiment reproducible and independent of the simulator, the Orin will not talk to the sim during measurements. Instead it **replays recorded policy requests** from local storage at a fixed rate.

Your job is to produce those recordings: run RoboLab episodes here with the policy server running on the Orin, and save every request the client sends and every response it gets back, byte for byte.

## What to build

1. **A recorder** that wraps the transport-level policy client for each VLA. When the environment variable `MCS_RECORD_DIR` is set, it writes the frames described below. When it is unset, RoboLab behaves exactly as before. Keep the patch to RoboLab minimal: a small module plus a few lines where the clients are created and where episodes start and end.
2. **A reader script** `inspect_recording.py` that validates a recording directory (see Verification).

### Where to hook

Record at the lowest level that still sees one message per server call, after serialization:

- **π0.5 (openpi):** `openpi_client.websocket_client_policy.WebsocketClientPolicy`. In `infer()`, the packed bytes are `self._packer.pack(obs)`, sent with `self._ws.send(data)`, and the response is `self._ws.recv()`. Wrap at that point. Do not record above `ActionChunkBroker` or any other client-side chunking, because those calls do not all reach the server. The first message the server sends on connect is its metadata, so record it once per session in the manifest.
- **GR00T:** `gr00t.policy.server_client.PolicyClient`, ZMQ REQ/REP with msgpack via `MsgSerializer`. Record the request bytes passed to `socket.send` and the reply bytes from `socket.recv`. RoboLab's GR00T client (in RoboLab's `policies/gr00t`) uses this client or an equivalent; find the real send/recv calls. Requests carry an endpoint name (`get_action`, `ping`, `reset` and so on): record every request and set `kind` to the endpoint name. Never call the `kill` endpoint: the server runs on the shared Orin.
- Find where RoboLab's evaluation loop starts and ends an episode, and where it knows the task name, seed and success, then call the recorder's `begin_episode` / `end_episode` there.

If the actual code differs from these descriptions, follow the real code and note the difference in your report.

### Recording format (must match exactly; the Orin replay client depends on it)

```
$MCS_RECORD_DIR/
  <vla>/                         # "pi05" or "gr00t"
    manifest.jsonl               # one JSON object per episode, appended at episode end
    session.json                 # written once per client session (see below)
    episodes/<episode_id>.msgpack
    robolab.patch                # `git diff` of RoboLab at recording time
```

`<episode_id>` is `<task>_<seed>_<UTC timestamp yyyymmddThhmmssZ>`.

**`episodes/<episode_id>.msgpack`** is a stream of msgpack maps appended one after another (no outer array), readable with `msgpack.Unpacker(file, raw=False)`. Each map is one server call:

| Key | Type | Meaning |
| --- | --- | --- |
| `i` | int | call index within the episode, from 0 |
| `kind` | str | `"infer"` for openpi; the endpoint name for GR00T |
| `step` | int | sim step at which the request was made |
| `t_send_ns` | int | `time.monotonic_ns()` just before send |
| `t_recv_ns` | int | `time.monotonic_ns()` just after the reply arrives |
| `request` | bin | exact bytes sent on the wire |
| `response` | bin | exact bytes received |

Take both timestamps around the send/recv only; do disk writes after `t_recv_ns`. The sim waits for each inference anyway, so write overhead does not change the observations.

**`manifest.jsonl`**, one object per episode: `episode_id`, `vla`, `task`, `seed`, `success` (bool), `n_calls`, `n_steps`, `wall_start` (ISO 8601), `wall_end`, `open_loop_horizon`, `server` (`host:port`), `transport` (`"openpi-websocket-msgpack_numpy"` or `"gr00t-zmq-msgpack"`).

**`session.json`**: `vla`, `server`, `server_metadata` (openpi's connect metadata decoded to JSON-safe types, or GR00T's ping reply), `robolab_commit` (`git rev-parse HEAD`), `robolab_dirty` (bool), client package versions (`openpi-client` or `gr00t`, `msgpack`, `msgpack-numpy`), `python`, `hostname`.

**Secrets:** if the GR00T client sends an API token inside each request, the raw bytes would contain it. Run the server without a token for recording. If a token is unavoidable, stop and report instead of storing it.

## Running the recordings

- **Policy servers run on the Orin**, at `<ORIN_IP>`: openpi on port 8000, GR00T on port 5555, unless told otherwise. Check you can reach them before starting.
- **Sim mode:** RoboLab's default blocking loop, where the sim waits for each inference. Do not use a latency-charged or wall-clock loop.
- **GR00T settings** (from Isaac-GR00T `examples/RoboLab/README.md`): checkpoint `nvidia/GR00T-N1.7-DROID`, embodiment `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT`, server with `--use-sim-policy-wrapper`, RoboLab `--open-loop-horizon 8`, cameras left exterior + left wrist, HWC uint8 images at 180×320 without letterboxing. These are server-side settings except the horizon; just confirm the client matches.
- **π0.5 settings:** RoboLab's own π0.5 (DROID) client defaults. Record what they are in your report.
- **Episodes:** 20 per VLA, **one episode on each of 20 different tasks**, using the same 20 tasks and seeds for both VLAs. Pick tasks from RoboLab-120 spread across its visual, procedural and relational axes, and list them in the report. Variety of scenes matters more than success.
- Turn video recording off unless it is free.

## Verification

`inspect_recording.py <dir>/<vla>` must:

1. Read `manifest.jsonl` and check that every episode file exists, with `n_calls` frames.
2. Decode every frame with `msgpack.Unpacker(raw=False)` and check the keys and types above. Check `i` runs 0..n-1, `t_recv_ns > t_send_ns`, and `step` never decreases.
3. Deserialize the first `request` and `response` of one episode with the transport's own decoder (`openpi_client.msgpack_numpy.unpackb` or `MsgSerializer.from_bytes`). Print the keys, array shapes and dtypes, and confirm the images have the expected shape and dtype.
4. Print per-episode call counts, success, and the median and p99 of `t_recv_ns - t_send_ns`. This is the Orin's live latency, including the network, and is useful as a sanity check.
5. Check that the success flags agree with RoboLab's own results output for the same run.

Also confirm that with `MCS_RECORD_DIR` unset, a short RoboLab run behaves exactly as before.

## Deliverables

- The recording directory for both VLAs, packed as `robolab-recordings-<yyyymmdd>.tar` (uncompressed is fine; the images barely compress), with its size and SHA-256.
- The recorder module, `inspect_recording.py`, and `robolab.patch`.
- A short report: the 20 tasks and seeds, π0.5 client settings, any place the real code differed from this file, `inspect_recording.py` output for both VLAs, and the copy command. The destination on the Orin is `~/Workspace/playground/Action-Models/memory-contention-study/recordings/`, for example:

  ```bash
  rsync -av --progress robolab-recordings-<yyyymmdd>.tar <orin-user>@<ORIN_IP>:~/Workspace/playground/Action-Models/memory-contention-study/recordings/
  ```

Ask before installing system packages, changing RoboLab behavior beyond the recorder hooks, or committing anything.
