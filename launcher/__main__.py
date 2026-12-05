# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""``uv run python -m launcher [--host 127.0.0.1] [--port 8090]``"""

import argparse
import ipaddress
import secrets

import uvicorn

from launcher.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="Web UI for launching RoboLab policy evaluations")
    parser.add_argument("--host", default="127.0.0.1",
                        help="Bind host (default 127.0.0.1). Any non-loopback host requires a token.")
    parser.add_argument("--port", type=int, default=8090)
    parser.add_argument("--token", default=None,
                        help="Access token for non-loopback binds (default: random, printed at start).")
    args = parser.parse_args()

    try:
        loopback = ipaddress.ip_address(args.host).is_loopback
    except ValueError:
        loopback = args.host == "localhost"
    token = None if loopback else (args.token or secrets.token_urlsafe(16))

    app = create_app(token=token)
    shown = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{shown}:{args.port}/" + (f"?token={token}" if token else "")
    print(f"RoboLab launcher: {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
