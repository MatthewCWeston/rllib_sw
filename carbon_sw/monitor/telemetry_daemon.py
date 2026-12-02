#!/usr/bin/env python3
"""
Lightweight 60-second background telemetry daemon for `carbon_sw`.
Never touches JAX/PyTorch or `/dev/vfio/0`; logs continuous hardware & training health
to `telemetry.jsonl` and refreshes `STATUS.md`.
"""
import json
import os
import sys
import time
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")

from carbon_sw.monitor.usage_monitor import STATUS_MD, MONITOR_DIR, collect_snapshot, format_markdown_status

TELEMETRY_JSONL = MONITOR_DIR / "telemetry.jsonl"


def main():
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    pid_file = MONITOR_DIR / "daemon.pid"
    pid_file.write_text(str(os.getpid()))
    print(f"[TELEMETRY-DAEMON] Started PID={os.getpid()} -> {TELEMETRY_JSONL}", flush=True)
    while True:
        try:
            snap = collect_snapshot()
            STATUS_MD.write_text(format_markdown_status(snap))
            slim = {
                "ts_utc": snap["ts_utc"],
                "elapsed_h": snap["campaign"]["elapsed_h"],
                "cpu_pct": snap["host"]["cpu_pct"],
                "ram_gib": snap["host"]["ram_used_gib"],
                "disk_free_gib": snap["host"]["disk_free_gib"],
                "oom_kills": snap["host"]["oom_kills"],
                "tpu_pid": snap["tpu"].get("owner_pid"),
                "hbm_gib": snap["tpu"].get("hbm_used_gib"),
                "duty_pct": snap["tpu"].get("duty_cycle_pct"),
                "tc_pct": snap["tpu"].get("tensorcore_util_pct"),
                "active_run": (snap["active_run"] or {}).get("run_id"),
                "active_status": (snap["active_run"] or {}).get("status"),
                "env_steps": (snap["active_run"] or {}).get("env_steps"),
                "env_sps": (snap["active_run"] or {}).get("env_sps"),
                "alerts": snap["alerts"],
            }
            with TELEMETRY_JSONL.open("a") as f:
                f.write(json.dumps(slim) + "\n")
        except Exception as e:
            print(f"[TELEMETRY-DAEMON] warn: {e}", file=sys.stderr, flush=True)
        time.sleep(60.0)


if __name__ == "__main__":
    main()
