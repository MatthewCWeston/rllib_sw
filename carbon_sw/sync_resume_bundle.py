#!/usr/bin/env python3
"""
Synchronizes `carbon_sw/resume_checkpoints/` with the latest clean milestone states
from Phase 1, Wave 1, Red-Team Gauntlets (`rt_w1`, `rt_w2`), and active/completed Wave 2 / Wave 3 runs.

Every bundled file is kept <= 7.5 MB (well below GitHub's 50 MB / 100 MB limits) by storing full
`(actor_params, critic_params)` for active learners and slim `(actor_params, arch_cfg, meta)` for
injected frozen red-team exploiters.
"""
import datetime as dt
import hashlib
import json
import os
import pickle
import shutil
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"


def sync_bundle(root: Path = Path("/content/rllib_sw/carbon_sw")):
    out = root / "resume_checkpoints"
    out.mkdir(parents=True, exist_ok=True)
    manifest = {
        "updated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "files": [],
    }

    def copy_full(src: Path, dst_name: str, desc: str):
        if not src.exists():
            return
        dst = out / dst_name
        shutil.copy2(src, dst)
        h = hashlib.sha1(dst.read_bytes()).hexdigest()
        mb = round(dst.stat().st_size / (1024 * 1024), 2)
        manifest["files"].append({"file": dst_name, "size_mb": mb, "sha1": h, "desc": desc})

    def copy_slim_actor(src: Path, dst_name: str, desc: str):
        if not src.exists():
            return
        with src.open("rb") as f:
            ck = pickle.load(f)
        slim = {
            "actor_params": ck["actor_params"],
            "arch_cfg": ck["arch_cfg"],
            "meta": ck.get("meta", {}),
            "source": f"{src.parent.name}/{src.name}",
        }
        dst = out / dst_name
        with dst.open("wb") as f:
            pickle.dump(slim, f, protocol=pickle.HIGHEST_PROTOCOL)
        h = hashlib.sha1(dst.read_bytes()).hexdigest()
        mb = round(dst.stat().st_size / (1024 * 1024), 2)
        manifest["files"].append({"file": dst_name, "size_mb": mb, "sha1": h, "desc": desc})

    # 1. Phase 1 scratch seeds
    copy_full(root / "runs/phase1/P1_A2_cross_swiglu/final.pkl", "p1_a2_cross_swiglu.pkl", "Phase 1A #1 scratch winner (L=14 SwiGLU cross_readout)")
    copy_full(root / "runs/phase1/P1B_S1_orbital/final.pkl", "p1b_s1_orbital.pkl", "Phase 1B orbital dynamics scratch lineage")

    # 2. Wave 1 (carbon_league_w1, 1.89B steps) champions & fortress
    copy_full(root / "runs/carbon_league_w1/main0_r400.pkl", "w1_main0_r400.pkl", "Wave 1 r=400 main_0 (#1 Elo 1235.74, Worst H2H 48.44%)")
    copy_full(root / "runs/carbon_league_w1/main1_r400.pkl", "w1_main1_r400.pkl", "Wave 1 r=400 main_1 (32.1% Nash pillar, #1 Random-Orbit)")
    copy_full(root / "runs/carbon_league_w1/main0_r360.pkl", "w1_main0_r360.pkl", "Wave 1 r=360 main_0 fortress milestone")
    copy_full(root / "runs/carbon_league_w1/expp_r400.pkl", "w1_expp_r400.pkl", "Wave 1 r=400 persistent exploiter (21.6% Nash pillar)")

    # 3. Latest Wave 2 (carbon_league_w2_apex) milestone checkpoints
    w2_dir = root / "runs/carbon_league_w2_apex"
    if w2_dir.exists():
        m0_ms = sorted(w2_dir.glob("main0_r*.pkl"))
        if m0_ms:
            tag = m0_ms[-1].stem.split("_")[-1]  # e.g. r120
            manifest["latest_w2_milestone"] = tag
            for prefix in ("main0", "main1", "expp", "expc"):
                copy_full(w2_dir / f"{prefix}_{tag}.pkl", f"w2_{prefix}_latest_milestone.pkl", f"Wave 2 {tag} {prefix} full state")

    # 4. Latest Wave 3 (carbon_league_w3_gm) milestone checkpoints (if started)
    w3_dir = root / "runs/carbon_league_w3_gm"
    if w3_dir.exists():
        m0_ms = sorted(w3_dir.glob("main0_r*.pkl"))
        if m0_ms:
            tag = m0_ms[-1].stem.split("_")[-1]
            manifest["latest_w3_milestone"] = tag
            for prefix in ("main0", "main1", "expp", "expc"):
                copy_full(w3_dir / f"{prefix}_{tag}.pkl", f"w3_{prefix}_latest_milestone.pkl", f"Wave 3 {tag} {prefix} full state")

    # 5. Harvested Red-Team exploiters (rt_w1 and rt_w2 if present)
    for gid in ("rt_w1", "rt_w2"):
        gs_path = root / f"runs/redteam/{gid}/gauntlet_summary.json"
        if gs_path.exists():
            gs = json.loads(gs_path.read_text())
            for i, p_str in enumerate(gs.get("harvested_exploiters", [])):
                src = Path(p_str)
                copy_slim_actor(src, f"{gid}_inj_{i:02d}.pkl", f"Harvested {gid} exploiter ({src.parent.name}/{src.name})")

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tot_mb = sum(x["size_mb"] for x in manifest["files"])
    max_mb = max((x["size_mb"] for x in manifest["files"]), default=0.0)
    print(f"[SYNC-RESUME] Bundled {len(manifest['files'])} files in {out} | total={tot_mb:.1f} MB | max_file={max_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    sync_bundle()
