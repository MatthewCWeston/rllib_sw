"""
Atomic heartbeat & metrics writer for `carbon_sw` TPU learners and evaluators.
Queries JAX HBM memory stats inside the active TPU process so external monitors
never need to touch `/dev/vfio/0` or acquire a libtpu lock.
"""
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

MONITOR_DIR = Path("/content/rllib_sw/carbon_sw/monitor")
ACTIVE_RUN_PATH = MONITOR_DIR / "active_run.json"
CAMPAIGN_START_UNIX = 1796156991.0  # 2026-12-01T20:29:51Z
CAMPAIGN_BUDGET_HOURS = 24.0


def get_jax_tpu_mem_stats() -> Dict[str, float]:
    """Safely read HBM usage from the already-initialized JAX TPU device."""
    try:
        import jax
        dev = jax.devices()[0]
        ms = dev.memory_stats() or {}
        gib = float(1024 ** 3)
        return {
            "tpu_kind": str(dev.device_kind),
            "hbm_used_gib": round(ms.get("bytes_in_use", 0) / gib, 3),
            "hbm_peak_gib": round(ms.get("peak_bytes_in_use", 0) / gib, 3),
            "hbm_limit_gib": round(ms.get("bytes_limit", 0) / gib, 3),
        }
    except Exception:
        return {}


def atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, default=str))
    os.replace(tmp, path)


class HeartbeatWriter:
    def __init__(self, run_dir: Path, run_id: str, phase: str, target_steps: int = 0):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.phase = phase
        self.target_steps = target_steps
        self.pid = os.getpid()
        self.t0 = time.time()
        self.hb_path = self.run_dir / "heartbeat.json"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self._metrics_f = self.metrics_path.open("a")

    def beat(
        self,
        metrics: Dict[str, Any],
        status: str = "running",
        write_metrics_line: bool = True,
    ) -> Dict[str, Any]:
        now = time.time()
        elapsed = now - self.t0
        camp_elapsed_h = (now - CAMPAIGN_START_UNIX) / 3600.0
        env_steps = int(metrics.get("env_steps", 0))
        sps = float(metrics.get("env_sps", env_steps / max(elapsed, 1e-6)))
        eta_sec: Optional[float] = None
        if self.target_steps > 0 and sps > 0 and env_steps < self.target_steps:
            eta_sec = round((self.target_steps - env_steps) / sps, 1)

        tpu_mem = get_jax_tpu_mem_stats()
        payload = {
            "ts_utc": datetime.fromtimestamp(now, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "ts_unix": round(now, 2),
            "campaign_elapsed_h": round(camp_elapsed_h, 3),
            "campaign_remaining_h": round(CAMPAIGN_BUDGET_HOURS - camp_elapsed_h, 3),
            "run_id": self.run_id,
            "phase": self.phase,
            "status": status,
            "pid": self.pid,
            "run_dir": str(self.run_dir),
            "elapsed_sec": round(elapsed, 1),
            "target_steps": self.target_steps,
            "eta_sec": eta_sec,
            **tpu_mem,
            **metrics,
        }
        atomic_write_json(self.hb_path, payload)
        atomic_write_json(ACTIVE_RUN_PATH, payload)
        if write_metrics_line:
            self._metrics_f.write(json.dumps(payload, default=str) + "\n")
            self._metrics_f.flush()
        return payload

    def close(self, final_metrics: Optional[Dict[str, Any]] = None, status: str = "completed") -> None:
        if final_metrics is not None:
            self.beat(final_metrics, status=status, write_metrics_line=False)
        else:
            try:
                cur = json.loads(self.hb_path.read_text()) if self.hb_path.exists() else {}
            except Exception:
                cur = {}
            cur["status"] = status
            cur["ts_unix"] = round(time.time(), 2)
            cur["ts_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            atomic_write_json(self.hb_path, cur)
            atomic_write_json(ACTIVE_RUN_PATH, cur)
        self._metrics_f.close()
