#!/usr/bin/env python3
"""
Phase 5: Final Grand Cross-Branch Championship Tournament (including `carbon_sw` champions!),
Matched 70M-Step Adversarial Red-Team Exploitability (`seed=9901`), Native `carbon_improvements`
RLlib + ONNX Export & Numerical Verification, and 100%-JAX-Free Official Python `SW_1v1_env.py` Eval!
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

SCRATCH = Path("/root/.gemini/antigravity-cli/brain/55b89ad2-b87c-4fa2-b3aa-0896479ad671/scratch")
VENV_PY = str(SCRATCH / "venv" / "bin" / "python")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--champ0", required=True)
    ap.add_argument("--champ1", required=True)
    ap.add_argument("--apex", required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="Optional extra name=path checkpoints for tournament")
    ap.add_argument("--tourn-games", type=int, default=1024)
    ap.add_argument("--py-games", type=int, default=1000)
    ap.add_argument("--mode", choices=["tourn", "audit", "export_and_py"], required=True)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Grand Cross-Branch Championship Tournament (1,024 g/pair Classic + 1,024 g/pair Random)
    if args.mode == "tourn":
        from ci_tpu.eval_tpu import (
            load_all_heldout_benchmarks,
            make_pkl_agent,
            make_scripted_agent,
            run_tournament,
        )
        from ci_tpu.env import scripted_rusher_bot
        benchmarks = load_all_heldout_benchmarks()
        agents = [
            make_pkl_agent("ci_champ0", args.champ0),
            make_pkl_agent("ci_champ1", args.champ1),
        ]
        if os.path.abspath(args.apex) not in (os.path.abspath(args.champ0), os.path.abspath(args.champ1)):
            agents.append(make_pkl_agent("ci_apex", args.apex))
        for item in args.extra:
            nm, pth = item.split("=", 1)
            agents.append(make_pkl_agent(nm, pth))

        for bname in (
            "carbon_final_agent_apex", "carbon_final_agent_partner", "carbon_final_agent",
            "unified_main1", "unified_boss",
            "neon_apex0", "neon_apex1",
            "claude_final", "pfsp", "1111", "bot_sniper",
        ):
            if bname in benchmarks:
                agents.append(benchmarks[bname])
        agents.append(make_scripted_agent("bot_rusher", scripted_rusher_bot))

        res_c = run_tournament(agents, n_games=args.tourn_games, random_orbit_prob=0.0, seed=8001, title="Grand Cross-Branch Classic (ro=0.0)")
        res_r = run_tournament(agents, n_games=args.tourn_games, random_orbit_prob=1.0, seed=8002, title="Grand Cross-Branch Random (ro=1.0)")

        comb = []
        for a in agents:
            nm = a.name
            ec, er = res_c["elo"][nm], res_r["elo"][nm]
            nc, nr = res_c["nash"][nm], res_r["nash"][nm]
            comb.append({
                "name": nm,
                "comb_elo": round(0.5 * (ec + er), 2),
                "classic_elo": round(ec, 2),
                "random_elo": round(er, 2),
                "comb_nash": round(0.5 * (nc + nr), 4),
                "classic_nash": round(nc, 4),
                "random_nash": round(nr, 4),
            })
        comb.sort(key=lambda x: x["comb_elo"], reverse=True)
        (out / "grand_tournament.json").write_text(json.dumps({"combined": comb, "classic": res_c, "random": res_r}, indent=2))
        print("\n=== GRAND CROSS-BRANCH COMBINED LEADERBOARD ===", flush=True)
        for rk, row in enumerate(comb, 1):
            print(f"  #{rk:2d} {row['name']:28s} | CombElo={row['comb_elo']:7.2f} (C={row['classic_elo']:7.2f} R={row['random_elo']:7.2f}) | "
                  f"Nash={row['comb_nash']*100:5.2f}% (C={row['classic_nash']*100:5.2f}% R={row['random_nash']*100:5.2f}%)", flush=True)
        return

    # 2. Matched 70M-Step Adversarial Red-Team Audit (seed=9901, exact match to carbon_sw Table 5.2!)
    if args.mode == "audit":
        env_tpu = dict(os.environ)
        env_tpu["PYTHONPATH"] = str(SCRATCH)
        env_tpu["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        env_tpu["JAX_COMPILATION_CACHE_DIR"] = str(SCRATCH / "jax_cache")
        (SCRATCH / "jax_cache").mkdir(parents=True, exist_ok=True)
        audit_dir = out / "redteam_70m_audit"
        audit_targets = [("ci_champ0", args.champ0), ("ci_champ1", args.champ1)]
        if os.path.abspath(args.apex) not in (os.path.abspath(args.champ0), os.path.abspath(args.champ1)):
            audit_targets.append(("ci_apex", args.apex))
        for nm, pth in audit_targets:
            rdir = audit_dir / f"audit_70m_{nm}"
            if (rdir / "summary.json").exists():
                continue
            print(f"\n=== Launching Matched 70M Red-Team Exploitability Audit vs {nm} (seed=9901) ===", flush=True)
            subprocess.run([
                sys.executable, "-m", "ci_tpu.redteam",
                "--run-id", f"audit_70m_{nm}", "--out-dir", str(audit_dir),
                "--target", pth, "--target-kind", "pkl",
                "--total-env-steps", "70000000",
                "--random-orbit-prob", "0.50",
                "--ff-type", "swiglu", "--cross-readout", "--hs-reentry-fix",
                "--seed", "9901", "--eval-every", "100",
            ], env=env_tpu, check=True)
        return

    # 3. Export Native `carbon_improvements` RLlib checkpoints + ONNX + PT (CPU venv, zero TPU!)
    if args.mode == "export_and_py":
        env_cpu = dict(os.environ)
        env_cpu["PYTHONPATH"] = f"/content/rllib_sw:{SCRATCH}"
        env_cpu["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        exp_root = out / "exported"
        to_export = [("final_agent", args.champ0), ("final_agent_partner", args.champ1), ("final_agent_apex", args.apex)]
        for ename, pth in to_export:
            edir = exp_root / ename
            edir.mkdir(parents=True, exist_ok=True)
            subprocess.run([VENV_PY, "-m", "ci_tpu.rllib_export", "--pkl", pth, "--out-dir", str(edir / "rllib_ckpt")], env=env_cpu, check=True)
            subprocess.run([VENV_PY, "-c", f"""
import pickle, torch
from ci_tpu.export_onnx import jax_actor_to_torch
with open({pth!r}, 'rb') as f: ck = pickle.load(f)
pt = jax_actor_to_torch(ck['actor_params'], dict(ck['arch_cfg']))
pt.eval()
ds, do = torch.zeros(1, 16), torch.zeros(1, 22)
dmf, dmfm = torch.zeros(1, 6, 9), torch.zeros(1, 6)
dmh, dmhm = torch.zeros(1, 6, 9), torch.zeros(1, 6)
torch.onnx.export(pt, (ds, do, dmf, dmfm, dmh, dmhm), {str(edir / 'actor.onnx')!r},
                  input_names=['self_obs', 'opp_obs', 'mf_obs', 'mf_mask', 'mh_obs', 'mh_mask'],
                  output_names=['logits'], opset_version=17, dynamo=False)
print('Exported ONNX:', {str(edir / 'actor.onnx')!r})
"""], env=env_cpu, check=True)

        for ename, _ in to_export:
            onnx_p = exp_root / ename / "actor.onnx"
            out_json = out / f"official_python_{ename}.json"
            print(f"\n=== Running 100%-JAX-Free Official Python SW_1v1_env.py Eval for {ename} ({args.py_games} g/cell) ===", flush=True)
            subprocess.run([
                VENV_PY, "-m", "ci_tpu.eval_python_official",
                "--onnx", str(onnx_p),
                "--n-games", str(args.py_games),
                "--workers", "20",
                "--out-json", str(out_json),
            ], env=env_cpu, check=True)


if __name__ == "__main__":
    main()
