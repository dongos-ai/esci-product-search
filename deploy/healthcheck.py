"""Local-only readiness check. Does not send query text or contact any remote service."""

from __future__ import annotations

import json
import os
import urllib.request


def main():
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open("http://127.0.0.1:8080/health", timeout=5) as response:
        status = json.load(response)
    if status != {"status": "ready", "bundle_id": os.environ["ESCI_EXPECTED_BUNDLE_ID"]}:
        raise SystemExit("unexpected ready bundle")


if __name__ == "__main__":
    main()
