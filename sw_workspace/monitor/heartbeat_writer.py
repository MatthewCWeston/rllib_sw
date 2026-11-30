"""Atomic heartbeat & JSONL metric writer for SpaceWar! experiments."""
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


class RunTracker:
    def __init__(self, run_dir: Path, run_id: str, config: Dict[str, Any]):
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.pid = os.getpid()
        self.start_time = time.time()
        self.hb_path = self.run_dir / "heartbeat.json"
        self.metrics_path = self.run_dir / "metrics.jsonl"
        (self.run_dir / "config.json").write_text(json.dumps(config, indent=2, default=str))
        self.update_heartbeat(status="running", env_steps=0, steps_per_sec=0.0, summary="initializing")

    def _atomic_write(self, path: Path, payload: Dict[str, Any]):
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, default=str))
        os.replace(tmp, path)

    def update_heartbeat(
        self,
        status: str = "running",
        env_steps: int = 0,
        steps_per_sec: float = 0.0,
        summary: str = "",
        extra: Optional[Dict[str, Any]] = None,
    ):
        payload = {
            "run_id": self.run_id,
            "pid": self.pid,
            "status": status,
            "timestamp": time.time(),
            "elapsed_sec": round(time.time() - self.start_time, 1),
            "env_steps": int(env_steps),
            "steps_per_sec": round(float(steps_per_sec), 1),
            "summary": summary,
        }
        if extra:
            payload.update(extra)
        self._atomic_write(self.hb_path, payload)

    def log_metrics(self, record: Dict[str, Any], summary: str = ""):
        rec = dict(record)
        rec["timestamp"] = time.time()
        rec["elapsed_sec"] = round(time.time() - self.start_time, 1)
        with self.metrics_path.open("a") as f:
            f.write(json.dumps(rec, default=str) + "\n")
        self.update_heartbeat(
            status="running",
            env_steps=int(rec.get("env_steps", 0)),
            steps_per_sec=float(rec.get("steps_per_sec", 0.0)),
            summary=summary,
            extra={k: v for k, v in rec.items() if k in (
                "iter", "loss", "vf_loss", "pg_loss", "entropy", "approx_kl",
                "clip_frac", "explained_var", "wr_vs_pfsp", "wr_vs_1111", "wr_vs_1110",
                "wr_vs_pfsp_rand", "mean_return", "episode_len", "bt_score",
            )},
        )

    def finish(self, status: str = "completed", env_steps: int = 0, summary: str = "done", extra: Optional[Dict[str, Any]] = None):
        elapsed = max(time.time() - self.start_time, 1e-6)
        self.update_heartbeat(
            status=status,
            env_steps=env_steps,
            steps_per_sec=env_steps / elapsed,
            summary=summary,
            extra=extra,
        )
