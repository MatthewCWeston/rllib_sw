#!/usr/bin/env python3
"""Zero-TPU progress inspector for `ci_runs` (safe to run concurrently with active TPU training)."""
import json
import sys
from pathlib import Path

SCRATCH = Path("/root/.gemini/antigravity-cli/brain/55b89ad2-b87c-4fa2-b3aa-0896479ad671/scratch")
RUNS = SCRATCH / "ci_runs"


def main():
    if not RUNS.exists():
        print("No ci_runs directory yet.")
        return
    for mp in sorted(RUNS.rglob("metrics.jsonl")):
        lines = [l for l in mp.read_text().splitlines() if l.strip()]
        if not lines:
            continue
        last = json.loads(lines[-1])
        rel = mp.parent.relative_to(RUNS)
        steps = last.get("env_steps", 0) / 1e6
        sps = last.get("env_sps", 0)
        elapsed = last.get("elapsed_sec", 0) / 60.0
        extra = ""
        if "int_elo_m0" in last:
            extra = (f" | elo=({last['int_elo_m0']},{last['int_elo_m1']}) "
                     f"m0_cb={last.get('main_0_carbon_final_agent_apex_c','-')}/{last.get('main_0_carbon_final_agent_apex_r','-')} "
                     f"m1_cb={last.get('main_1_carbon_final_agent_apex_c','-')}/{last.get('main_1_carbon_final_agent_apex_r','-')}")
        elif "pfsp_c" in last:
            extra = (f" | pfsp={last['pfsp_c']}/{last['pfsp_r']} "
                     f"um1={last.get('unified_main1_c','-')}/{last.get('unified_main1_r','-')} "
                     f"cb={last.get('carbon_final_agent_apex_c','-')}/{last.get('carbon_final_agent_apex_r','-')}")
        print(f"{str(rel):32s} | {steps:7.1f}M | {elapsed:5.1f}m | {sps:7,.0f} sps{extra}")


if __name__ == "__main__":
    main()
