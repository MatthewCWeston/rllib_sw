#!/usr/bin/env python3
"""Lightweight 60s background telemetry sampler (never touches TPU lock)."""
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import usage_monitor

STOP = False


def _handle(sig, frame):
    global STOP
    STOP = True


signal.signal(signal.SIGTERM, _handle)
signal.signal(signal.SIGINT, _handle)

if __name__ == "__main__":
    interval = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    while not STOP:
        try:
            usage_monitor.collect_snapshot(write_log=True)
        except Exception as e:
            print(f"[telemetry_daemon] error: {e}", flush=True)
        for _ in range(interval):
            if STOP:
                break
            time.sleep(1)
