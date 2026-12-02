#!/usr/bin/env python3
"""
Non-Locking Hardware, TPU & Training Watchdog for `carbon_sw`.
IMPORTANT: Never imports `jax` or `torch` so it CANNOT contend for `/dev/vfio/0`.
Reads TPU utilization via `tpu_info` gRPC runtime metrics + JAX worker `heartbeat.json`.
"""
import argparse
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import psutil

CARBON_DIR = Path("/content/rllib_sw/carbon_sw")
MONITOR_DIR = CARBON_DIR / "monitor"
RUNS_DIR = CARBON_DIR / "runs"
ACTIVE_RUN_PATH = MONITOR_DIR / "active_run.json"
HEARTBEAT_LOG_MD = MONITOR_DIR / "heartbeat_log.md"
STATUS_MD = CARBON_DIR / "STATUS.md"

CAMPAIGN_START_UNIX = 1796156991.0  # 2026-12-01T20:29:51Z
CAMPAIGN_BUDGET_HOURS = 24.0


def query_tpu_non_locking() -> Dict[str, Any]:
    """Query TPU chip owner PID and gRPC runtime metrics without touching libtpu."""
    info: Dict[str, Any] = {
        "chip_present": Path("/dev/vfio/0").exists(),
        "owner_pid": None,
        "hbm_used_gib": None,
        "hbm_total_gib": None,
        "duty_cycle_pct": None,
        "tensorcore_util_pct": None,
    }
    try:
        from tpu_info import device as tpu_dev
        from tpu_info import metrics as tpu_met
        chips = tpu_dev.get_local_chips()
        if chips:
            chip_type, count = chips[0]
            info["chip_type"] = str(chip_type)
            info["chip_count"] = int(count)
            owners = tpu_dev.get_chip_owners()
            if owners:
                info["owner_pid"] = list(owners.values())[0]
        try:
            usages = tpu_met.get_chip_usage(chips[0][0]) if chips else []
            if usages:
                u0 = usages[0]
                info["hbm_used_gib"] = round(u0.memory_usage / (1024 ** 3), 3)
                info["hbm_total_gib"] = round(u0.total_memory / (1024 ** 3), 3)
                info["duty_cycle_pct"] = round(float(u0.duty_cycle_pct), 2)
        except Exception:
            pass
        try:
            tc = tpu_met.get_tensorcore_utilization()
            if tc:
                info["tensorcore_util_pct"] = round(float(tc[0].value), 2)
        except Exception:
            pass
    except Exception as e:
        info["tpu_info_error"] = str(e)
    return info


def query_cgroup_oom() -> Dict[str, int]:
    out = {"oom": 0, "oom_kill": 0}
    p = Path("/sys/fs/cgroup/memory.events")
    if p.exists():
        for line in p.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) == 2 and parts[0] in out:
                out[parts[0]] = int(parts[1])
    return out


def find_worker_processes() -> List[Dict[str, Any]]:
    workers = []
    my_pid = os.getpid()
    now = time.time()
    for proc in psutil.process_iter(["pid", "name", "cmdline", "create_time", "memory_info", "cpu_percent"]):
        try:
            pid = proc.info["pid"]
            if pid == my_pid:
                continue
            cmd = " ".join(proc.info.get("cmdline") or [])
            if any(k in cmd for k in ("carbon_sw", "unified_sw", "train_", "redteam", "eval_")) and "telemetry_daemon" not in cmd and "usage_monitor" not in cmd:
                rss_gib = (proc.info["memory_info"].rss if proc.info.get("memory_info") else 0) / (1024 ** 3)
                workers.append({
                    "pid": pid,
                    "uptime_min": round((now - (proc.info.get("create_time") or now)) / 60.0, 1),
                    "rss_gib": round(rss_gib, 3),
                    "cmd": cmd[:180],
                })
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return workers


def collect_snapshot() -> Dict[str, Any]:
    now = time.time()
    elapsed_h = (now - CAMPAIGN_START_UNIX) / 3600.0
    rem_h = CAMPAIGN_BUDGET_HOURS - elapsed_h

    vm = psutil.virtual_memory()
    dk = shutil.disk_usage("/content")
    cpu_pct = psutil.cpu_percent(interval=0.2)
    load1, load5, load15 = os.getloadavg()
    oom = query_cgroup_oom()
    tpu = query_tpu_non_locking()
    workers = find_worker_processes()

    active_run = None
    if ACTIVE_RUN_PATH.exists():
        try:
            active_run = json.loads(ACTIVE_RUN_PATH.read_text())
        except Exception:
            active_run = None

    # Fallback HBM stats from JAX heartbeat if libtpu gRPC metrics are N/A
    if active_run and tpu["hbm_used_gib"] is None and "hbm_used_gib" in active_run:
        tpu["hbm_used_gib"] = active_run.get("hbm_used_gib")
        tpu["hbm_peak_gib"] = active_run.get("hbm_peak_gib")
        tpu["hbm_total_gib"] = active_run.get("hbm_limit_gib")

    alerts: List[str] = []
    if oom["oom_kill"] > 0:
        alerts.append(f"CRITICAL: cgroup oom_kill={oom['oom_kill']}")
    if vm.used / (1024 ** 3) > 38.0:
        alerts.append(f"WARN: High host RAM used ({vm.used/(1024**3):.1f} GiB / {vm.total/(1024**3):.1f} GiB)")
    if dk.free / (1024 ** 3) < 15.0:
        alerts.append(f"WARN: Low disk free ({dk.free/(1024**3):.1f} GiB)")

    if active_run:
        hb_age = now - float(active_run.get("ts_unix", now))
        st = active_run.get("status", "unknown")
        rpid = active_run.get("pid")
        pid_alive = psutil.pid_exists(int(rpid)) if rpid else False
        if st == "running":
            if not pid_alive:
                alerts.append(f"ALERT: Active run '{active_run.get('run_id')}' PID {rpid} exited unexpectedly!")
            elif hb_age > 600:
                alerts.append(f"ALERT: Active run '{active_run.get('run_id')}' heartbeat stalled ({hb_age:.0f}s old)!")
        for k, v in active_run.items():
            if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
                alerts.append(f"CRITICAL: NaN/Inf in metric '{k}' of {active_run.get('run_id')}!")
        ent = active_run.get("entropy", active_run.get("m0_ent"))
        if isinstance(ent, (int, float)) and ent < 0.20:
            alerts.append(f"WARN: Low policy entropy ({ent:.3f}) in {active_run.get('run_id')}")
        kl = active_run.get("approx_kl", active_run.get("m0_kl"))
        if isinstance(kl, (int, float)) and kl > 0.045:
            alerts.append(f"WARN: High approx_kl ({kl:.4f}) in {active_run.get('run_id')}")
        sp_dr = active_run.get("sp_dr", active_run.get("m0_sp_dr"))
        if isinstance(sp_dr, (int, float)) and sp_dr > 0.55:
            alerts.append(f"WARN: High self-play draw rate ({sp_dr:.3f}) — potential truce drift!")
    else:
        if not workers:
            alerts.append("INFO: TPU currently idle (no active run).")

    # Summarize recent runs
    recent_runs = []
    if RUNS_DIR.exists():
        hbs = sorted(RUNS_DIR.glob("*/heartbeat.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:8]
        for hbp in hbs:
            try:
                d = json.loads(hbp.read_text())
                recent_runs.append({
                    "run_id": d.get("run_id"),
                    "phase": d.get("phase"),
                    "status": d.get("status"),
                    "env_steps_M": round(float(d.get("env_steps", 0)) / 1e6, 2),
                    "env_sps": d.get("env_sps"),
                    "elapsed_min": round(float(d.get("elapsed_sec", 0)) / 60.0, 1),
                })
            except Exception:
                pass

    return {
        "ts_utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "ts_unix": round(now, 2),
        "campaign": {
            "elapsed_h": round(elapsed_h, 3),
            "remaining_h": round(rem_h, 3),
            "pct_used": round(100.0 * elapsed_h / CAMPAIGN_BUDGET_HOURS, 2),
        },
        "host": {
            "cpu_pct": round(cpu_pct, 1),
            "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
            "ram_used_gib": round(vm.used / (1024 ** 3), 2),
            "ram_total_gib": round(vm.total / (1024 ** 3), 2),
            "disk_free_gib": round(dk.free / (1024 ** 3), 2),
            "disk_total_gib": round(dk.total / (1024 ** 3), 2),
            "oom_kills": oom["oom_kill"],
        },
        "tpu": tpu,
        "workers": workers,
        "active_run": active_run,
        "recent_runs": recent_runs,
        "alerts": alerts,
    }


def format_markdown_status(snap: Dict[str, Any]) -> str:
    c = snap["campaign"]
    h = snap["host"]
    t = snap["tpu"]
    ar = snap["active_run"]
    lines = [
        f"# `carbon_sw` Autonomous 24h Campaign Status",
        f"- **Timestamp (UTC)**: `{snap['ts_utc']}`",
        f"- **Campaign Clock**: `{c['elapsed_h']:.2f}h / {CAMPAIGN_BUDGET_HOURS:.1f}h` (`{c['pct_used']:.1f}%` elapsed, `{c['remaining_h']:.2f}h` remaining)",
        f"- **TPU v5e-1**: Owner PID=`{t.get('owner_pid')}` | HBM=`{t.get('hbm_used_gib')}/{t.get('hbm_total_gib')} GiB` (peak `{t.get('hbm_peak_gib')}`) | Duty=`{t.get('duty_cycle_pct')}%` | TC=`{t.get('tensorcore_util_pct')}%`",
        f"- **Host**: CPU=`{h['cpu_pct']}%` (load `{h['load_avg']}`) | RAM=`{h['ram_used_gib']}/{h['ram_total_gib']} GiB` | Disk Free=`{h['disk_free_gib']} GiB` | OOM kills=`{h['oom_kills']}`",
    ]
    if ar:
        eta_m = f"{ar['eta_sec']/60.0:.1f}m" if ar.get("eta_sec") is not None else "N/A"
        lines.append(
            f"- **Active Run**: `{ar.get('run_id')}` (`{ar.get('phase')}`, `{ar.get('status')}`) — "
            f"`{float(ar.get('env_steps', 0))/1e6:.1f}M` steps @ `{ar.get('env_sps')}` sps | "
            f"elapsed `{float(ar.get('elapsed_sec', 0))/60.0:.1f}m` | ETA `{eta_m}`"
        )
        interesting = {
            k: v for k, v in ar.items()
            if k in (
                "iter", "round", "explained_var", "entropy", "approx_kl", "sp_dr",
                "m0_ev", "m0_ent", "m0_kl", "m0_sp_dr", "ep_sc", "er_sc", "el_sc",
                "bt_m0", "bt_m1", "m0_worst_int", "m1_worst_int",
                "pfsp_c", "pfsp_r", "neon_apex0_c", "neon_apex0_r", "unified_main1_c", "unified_main1_r",
                "main_0_neon_apex0_c", "main_0_neon_apex0_r", "main_0_unified_main1_c", "main_0_unified_main1_r",
                "exploit_classic", "exploit_rand",
            )
        }
        if interesting:
            lines.append(f"  - **Latest Metrics**: `{json.dumps(interesting)}`")
    if snap["alerts"]:
        lines.append("- **Alerts / Watchdog**:")
        for al in snap["alerts"]:
            lines.append(f"  - {al}")
    else:
        lines.append("- **Alerts / Watchdog**: `ALL_GREEN`")
    if snap["recent_runs"]:
        lines.append("\n## Recent Runs")
        for r in snap["recent_runs"]:
            lines.append(f"- `{r['run_id']}` (`{r['phase']}`): `{r['status']}` | `{r['env_steps_M']}M` steps | `{r['env_sps']}` sps | `{r['elapsed_min']}m`")
    return "\n".join(lines) + "\n"


def append_heartbeat_checkin(snap: Dict[str, Any], note: str = "") -> None:
    MONITOR_DIR.mkdir(parents=True, exist_ok=True)
    if not HEARTBEAT_LOG_MD.exists():
        HEARTBEAT_LOG_MD.write_text(
            "# `carbon_sw` Autonomous Heartbeat Check-In Log\n\n"
            "| UTC Time | Elapsed (h) | Rem (h) | TPU PID / HBM | RAM (GiB) | Active Run | Steps / SPS | Alerts / Notes |\n"
            "|---|---:|---:|---|---:|---|---|---|\n"
        )
    c = snap["campaign"]
    h = snap["host"]
    t = snap["tpu"]
    ar = snap["active_run"] or {}
    run_s = f"{ar.get('run_id', 'idle')} ({ar.get('status', '-')})"
    st_s = f"{float(ar.get('env_steps', 0))/1e6:.1f}M @ {ar.get('env_sps', '-')}" if ar else "-"
    tpu_s = f"pid={t.get('owner_pid')} hbm={t.get('hbm_used_gib')}G duty={t.get('duty_cycle_pct')}%"
    al_s = "; ".join(snap["alerts"]) if snap["alerts"] else "GREEN"
    if note:
        al_s = f"{al_s} | {note}"
    row = f"| `{snap['ts_utc']}` | {c['elapsed_h']:.2f} | {c['remaining_h']:.2f} | {tpu_s} | {h['ram_used_gib']:.1f}/{h['ram_total_gib']:.1f} | `{run_s}` | {st_s} | {al_s} |\n"
    with HEARTBEAT_LOG_MD.open("a") as f:
        f.write(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--append-log", action="store_true")
    ap.add_argument("--note", type=str, default="")
    args = ap.parse_args()

    snap = collect_snapshot()
    md = format_markdown_status(snap)
    STATUS_MD.parent.mkdir(parents=True, exist_ok=True)
    STATUS_MD.write_text(md)
    if args.append_log:
        append_heartbeat_checkin(snap, note=args.note)
    if args.json:
        print(json.dumps(snap, indent=2))
    else:
        print(md, end="")


if __name__ == "__main__":
    main()
