#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
import time
import urllib.error
import urllib.request


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--interval", type=float, default=2)
    args = parser.parse_args()
    deadline = time.monotonic() + args.timeout
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(args.url, timeout=5) as response:
                if 200 <= response.status < 300:
                    print(f"ready: {args.url}")
                    return 0
        except (urllib.error.URLError, TimeoutError) as exc:
            last_error = exc
        time.sleep(args.interval)
    print(f"timeout waiting for {args.url}: {last_error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
