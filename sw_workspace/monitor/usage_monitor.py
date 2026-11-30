#!/usr/bin/env python3
"""
Autonomous Usage Monitor, Stall Detector, and Heartbeat Reporter for SpaceWar! RL.
Safe to run while TPU training processes are active (NEVER initializes JAX/PJRT).
"""
import argparse
import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import psutil

WORKSPACE = Path("/content/sw_workspace")
MONITOR_DIR = WORKSPACE / "monitor"
EXPERIMENTS_DIR = WORKSPACE / "experiments"
SESSION_CONFIG_PATH = MONITOR_DIR / "session_config.json"
TELEMETRY_PATH = MONITOR_DIR / "telemetry.jsonl"
REGISTRY_PATH = MONITOR_DIR / "run_registry.json"
HEARTBEAT_LOG_PATH = MONITOR_DIR / "heartbeat_log.md"
ARTIFACT_DASHBOARD = Path(
    "/root/.gemini/antigravity-cli/brain/4d6b03ec-fa64-4323-a6ef-d35986cabb9b/experiment_dashboard.md"
)


def utc_now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def parse_tpu_info() -> dict:
    """Query tpu-info without locking /dev/vfio/0."""
    info = {
        "available": False,
        "pid": None,
        "hbm_used_gib": None,
        "hbm_total_gib": 16.0,
        "duty_cycle_pct": None,
        "tensorcore_util_pct": None,
        "raw_error": None,
    }
    try:
        proc = subprocess.run(
            ["tpu-info"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        out = proc.stdout + "\n" + proc.stderr
        info["available"] = proc.returncode == 0

        # Parse PID from TPU Chips table: | /dev/vfio/0 | TPU v5e chip | 1 | 12345 |
        m_pid = re.search(r"\|\s*/dev/vfio/\d+\s*\|[^|]+\|\s*\d+\s*\|\s*(\d+|N/A)\s*\|", out)
        if m_pid and m_pid.group(1) != "N/A":
            info["pid"] = int(m_pid.group(1))

        # Parse HBM & Duty cycle: | 0 | 2.34 GiB / 15.75 GiB | 85.20% |
        m_hbm = re.search(
            r"\|\s*0\s*\|\s*([\d.]+)\s*GiB\s*/\s*([\d.]+)\s*GiB\s*\|\s*([\d.]+)%\s*\|",
            out,
        )
        if m_hbm:
            info["hbm_used_gib"] = float(m_hbm.group(1))
            info["hbm_total_gib"] = float(m_hbm.group(2))
            info["duty_cycle_pct"] = float(m_hbm.group(3))

        # Parse TensorCore Utilization: | 0 | 72.10% |
        tc_section = out.split("TensorCore Utilization")
        if len(tc_section) > 1:
            m_tc = re.search(r"\|\s*0\s*\|\s*([\d.]+)%\s*\|", tc_section[-1])
            if m_tc:
                info["tensorcore_util_pct"] = float(m_tc.group(1))
    except Exception as e:
        info["raw_error"] = str(e)
    return info


def get_system_metrics() -> dict:
    cpu_pct = psutil.cpu_percent(interval=0.5)
    vm = psutil.virtual_memory()
    du = shutil.disk_usage("/content")

    cgroup_oom = 0
    cgroup_mem_gb = None
    try:
        ev_path = Path("/sys/fs/cgroup/memory.events")
        if ev_path.exists():
            for line in ev_path.read_text().splitlines():
                if line.startswith("oom_kill "):
                    cgroup_oom = int(line.split()[1])
        cur_path = Path("/sys/fs/cgroup/memory.current")
        if cur_path.exists():
            cgroup_mem_gb = int(cur_path.read_text().strip()) / (1024**3)
    except Exception:
        pass

    # Active python training processes
    py_procs = []
    for p in psutil.process_iter(["pid", "name", "cmdline", "cpu_percent", "memory_info", "create_time"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if any(k in cmd for k in ["sw_workspace", "rllib_sw", "ppo_jax", "league_jax", "tournament", "redteam"]):
                if "usage_monitor.py" in cmd:
                    continue
                py_procs.append({
                    "pid": p.info["pid"],
                    "rss_gib": round(p.info["memory_info"].rss / (1024**3), 2),
                    "uptime_min": round((time.time() - p.info["create_time"]) / 60.0, 1),
                    "cmd": cmd[:140],
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    return {
        "cpu_pct": round(cpu_pct, 1),
        "ram_used_gib": round(vm.used / (1024**3), 2),
        "ram_total_gib": round(vm.total / (1024**3), 2),
        "ram_pct": round(vm.percent, 1),
        "cgroup_mem_gib": round(cgroup_mem_gb, 2) if cgroup_mem_gb is not None else None,
        "cgroup_oom_kills": cgroup_oom,
        "disk_used_gib": round(du.used / (1024**3), 2),
        "disk_free_gib": round(du.free / (1024**3), 2),
        "disk_pct": round(100.0 * du.used / du.total, 1),
        "active_procs": py_procs,
    }


def scan_experiments() -> list:
    runs = []
    if not EXPERIMENTS_DIR.exists():
        return runs
    now_ts = time.time()
    for run_dir in sorted(EXPERIMENTS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        hb_path = run_dir / "heartbeat.json"
        metrics_path = run_dir / "metrics.jsonl"
        entry = {
            "run_id": run_dir.name,
            "status": "unknown",
            "age_sec": None,
            "latest": {},
        }
        if hb_path.exists():
            try:
                hb = json.loads(hb_path.read_text())
                entry["latest"] = hb
                ts = hb.get("timestamp", hb_path.stat().st_mtime)
                entry["age_sec"] = round(now_ts - ts, 1)
                pid = hb.get("pid")
                if hb.get("status") in ("completed", "failed", "stopped"):
                    entry["status"] = hb["status"]
                elif pid and psutil.pid_exists(pid):
                    entry["status"] = "stalled" if entry["age_sec"] > 600 else "running"
                else:
                    entry["status"] = "crashed"
            except Exception as e:
                entry["status"] = f"parse_error:{e}"
        elif metrics_path.exists():
            entry["age_sec"] = round(now_ts - metrics_path.stat().st_mtime, 1)
            entry["status"] = "no_heartbeat"
        runs.append(entry)
    return runs


def get_budget_info() -> dict:
    now = utc_now()
    if SESSION_CONFIG_PATH.exists():
        cfg = json.loads(SESSION_CONFIG_PATH.read_text())
        start = datetime.datetime.fromisoformat(cfg["session_start_utc"].replace("Z", "+00:00"))
        budget_h = float(cfg.get("budget_hours", 23.5))
    else:
        start = now
        budget_h = 23.5
    elapsed_h = (now - start).total_seconds() / 3600.0
    remaining_h = max(0.0, budget_h - elapsed_h)
    return {
        "now_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "elapsed_hours": round(elapsed_h, 2),
        "remaining_hours": round(remaining_h, 2),
        "budget_pct": round(100.0 * elapsed_h / budget_h, 1),
    }


def detect_alerts(sys_m: dict, tpu_m: dict, runs: list) -> list:
    alerts = []
    if sys_m["ram_pct"] > 85.0:
        alerts.append(f"HIGH RAM: {sys_m['ram_pct']}% ({sys_m['ram_used_gib']} GiB)")
    if sys_m["disk_pct"] > 80.0:
        alerts.append(f"HIGH DISK: {sys_m['disk_pct']}% ({sys_m['disk_free_gib']} GiB free)")
    if sys_m["cgroup_oom_kills"] > 0:
        alerts.append(f"OOM KILLS DETECTED: {sys_m['cgroup_oom_kills']}")
    for r in runs:
        if r["status"] == "stalled":
            alerts.append(f"STALLED RUN: {r['run_id']} (no update for {r['age_sec']}s)")
        elif r["status"] == "crashed":
            alerts.append(f"CRASHED RUN: {r['run_id']} (PID gone without completed status)")
        latest = r.get("latest", {})
        for k in ("loss", "vf_loss", "pg_loss", "entropy"):
            val = latest.get(k)
            if isinstance(val, (int, float)) and (val != val or abs(val) > 1e8):
                alerts.append(f"NUMERICAL ISSUE in {r['run_id']}: {k}={val}")
        ent = latest.get("entropy")
        if isinstance(ent, (int, float)) and ent < 0.08:
            alerts.append(f"LOW ENTROPY COLLAPSE RISK in {r['run_id']}: entropy={ent:.4f}")
    return alerts


def collect_snapshot(write_log: bool = True) -> dict:
    snap = {
        "budget": get_budget_info(),
        "system": get_system_metrics(),
        "tpu": parse_tpu_info(),
        "experiments": scan_experiments(),
    }
    snap["alerts"] = detect_alerts(snap["system"], snap["tpu"], snap["experiments"])
    if write_log:
        MONITOR_DIR.mkdir(parents=True, exist_ok=True)
        with TELEMETRY_PATH.open("a") as f:
            f.write(json.dumps(snap) + "\n")
    return snap


def print_status(snap: dict):
    b = snap["budget"]
    s = snap["system"]
    t = snap["tpu"]
    print("=" * 72)
    print(
        f"HEARTBEAT STATUS @ {b['now_utc']} | "
        f"Elapsed: {b['elapsed_hours']:.2f}h / Remaining: {b['remaining_hours']:.2f}h ({b['budget_pct']}%)"
    )
    print("-" * 72)
    print(
        f"CPU: {s['cpu_pct']:5.1f}% | "
        f"RAM: {s['ram_used_gib']:.2f}/{s['ram_total_gib']:.1f} GiB ({s['ram_pct']}%) | "
        f"Disk Free: {s['disk_free_gib']:.1f} GiB ({s['disk_pct']}% used) | "
        f"OOMs: {s['cgroup_oom_kills']}"
    )
    hbm_str = (
        f"{t['hbm_used_gib']:.2f}/{t['hbm_total_gib']:.2f} GiB"
        if t["hbm_used_gib"] is not None
        else "idle/N/A"
    )
    dc_str = f"{t['duty_cycle_pct']:.1f}%" if t["duty_cycle_pct"] is not None else "N/A"
    tc_str = f"{t['tensorcore_util_pct']:.1f}%" if t["tensorcore_util_pct"] is not None else "N/A"
    print(f"TPU v5e-1: PID={t['pid']} | HBM={hbm_str} | Duty={dc_str} | TensorCore={tc_str}")
    if s["active_procs"]:
        print("Active Worker Processes:")
        for p in s["active_procs"]:
            print(f"  PID {p['pid']:6d} | RSS={p['rss_gib']:5.2f} GiB | up={p['uptime_min']:6.1f}m | {p['cmd']}")
    else:
        print("Active Worker Processes: None")

    if snap["experiments"]:
        print("-" * 72)
        print("Experiments:")
        for r in snap["experiments"]:
            lat = r.get("latest", {})
            steps = lat.get("env_steps", 0)
            sps = lat.get("steps_per_sec", 0)
            wr_pfsp = lat.get("wr_vs_pfsp", None)
            wr_str = f"WR_vs_pfsp={wr_pfsp:.3f}" if isinstance(wr_pfsp, (int, float)) else ""
            extra = lat.get("summary", "")
            print(
                f"  [{r['status']:9s}] {r['run_id']:28s} | steps={steps:>12,} | "
                f"sps={sps:>9,.0f} | age={r['age_sec']}s | {wr_str} {extra}"
            )
    if snap["alerts"]:
        print("-" * 72)
        print("ALERTS:")
        for a in snap["alerts"]:
            print(f"  [!] {a}")
    print("=" * 72)


def log_heartbeat_note(note: str):
    snap = collect_snapshot(write_log=True)
    b = snap["budget"]
    s = snap["system"]
    t = snap["tpu"]
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    if not HEARTBEAT_LOG_PATH.exists():
        HEARTBEAT_LOG_PATH.write_text("# SpaceWar! Autonomous Heartbeat Log\n\n")
    with HEARTBEAT_LOG_PATH.open("a") as f:
        f.write(
            f"- **{b['now_utc']}** (+{b['elapsed_hours']:.2f}h) | "
            f"RAM {s['ram_used_gib']:.1f}G | DiskFree {s['disk_free_gib']:.0f}G | "
            f"TPU PID={t['pid']} Duty={t['duty_cycle_pct']}% | {note}\n"
        )
    return snap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--status", action="store_true", help="Print live status snapshot")
    parser.add_argument("--no-log", action="store_true", help="Do not append to telemetry.jsonl")
    parser.add_argument("--note", type=str, default=None, help="Append a check-in note to heartbeat_log.md")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    if args.note:
        snap = log_heartbeat_note(args.note)
    else:
        snap = collect_snapshot(write_log=not args.no_log)

    if args.json:
        print(json.dumps(snap, indent=2))
    else:
        print_status(snap)


if __name__ == "__main__":
    main()
