#!/bin/bash
# End of the run, unattended: wait for all training runs to finish, select the final agent on the pfsp-free pool
# (GPU env, 2048 games per cell, fixed + random-orbit starts), then run the final evaluation + export and two
# exploitability probes (final agent and, for reference, the release pfsp agent; identical settings).
#   nohup bash fastsw/endgame.sh > logs/endgame.log 2>&1 &
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
echo "$(date +%H:%M) endgame: waiting for training to finish"
while pgrep -f "[f]astsw.train" > /dev/null; do sleep 20; done
echo "$(date +%H:%M) training finished; stopping trackers"
pkill -f "[p]ool_track.sh"; pkill -f "[c]pu_track.sh"; sleep 2
pkill -f "[f]astsw.pool_cpu"; pkill -f "[f]astsw.validate_cpu"; sleep 3
# shortlist: top 6 A2 snapshots (it >= 7000) by the CPU pool score of logs/pool_track.log (same pool, 480 g/cell),
# plus the two newest it??00 snapshots and final.pt (not yet scored by the tracker)
CANDS=$(python3 - << 'PY'
import glob, re
sc = {}
for l in open("logs/pool_track.log"):
    m = re.search(r"(runs/A2/it(\d+)\.pt): pool mean ([0-9.]+)", l)
    if m and int(m.group(2)) >= 7000:
        sc[m.group(1)] = float(m.group(3))
top = sorted(sc, key=sc.get, reverse=True)[:6]
snaps = sorted(f for f in glob.glob("runs/A2/it0[7-9]?00.pt"))
c = top + [f for f in snaps[-2:] if f not in top] + glob.glob("runs/A2/final.pt")
print(" ".join(sorted(set(c), key=c.index)))
PY
)
echo "candidates: $CANDS"
bash fastsw/select_final.sh $CANDS > logs/endgame_select.txt 2>&1
# pick: best pool mean among candidates scoring >= .9 against both release agents 1110 and 1111 (every start mode)
FINAL=$(python3 - $CANDS << 'PY'
import sys
cands = sys.argv[1:]
txt = open("logs/endgame_select.txt").read().splitlines()
hdr = [l for l in txt if l.startswith("agent")][-1].split()[1:-2]
lines = [l for l in txt if "(" in l and not l.startswith(("agent", "==="))][-len(cands):]
best = None
for path, l in zip(cands, lines):
    f = l.split()
    cells = [float(c.split("(")[0]) for c in f[1:-2]]
    mean = float(f[-2])
    basic = [s for h, s in zip(hdr, cells) if h.startswith("1110") or h.startswith("1111")]
    ok = min(basic) >= 0.9
    print(f"{path} mean {mean:.3f} min {float(f[-1]):.3f} basic-min {min(basic):.3f} ok={ok}", file=sys.stderr)
    if ok and (best is None or mean > best[0]):
        best = (mean, path)
if best is None:  # nobody passes the basic check: fall back to the best mean
    best = max((float(l.split()[-2]), p) for p, l in zip(cands, lines))
print(best[1])
PY
)
echo "$(date +%H:%M) FINAL = $FINAL"
echo "$FINAL" > logs/final_choice.txt
cp "$FINAL" runs/final_agent.pt
# exploitability probes (GPU, ~15 min) run alongside the CPU part of the final evaluation; the GPU part of the
# final evaluation waits for the probes (GPU memory)
bash fastsw/probe_exploit.sh runs/final_agent.pt P_final 150 7 --draw-reward -0.5 --step-cost 1e-3 --mem-frac 0.3
bash fastsw/probe_exploit.sh checkpoints_release/pfsp P_pfsp 150 7 --draw-reward -0.5 --step-cost 1e-3 --mem-frac 0.3
RR="runs/S1/it02200.pt runs/league3/A2_it05000.pt $(ls runs/league3/X4_it*.pt | sort | tail -1)"
ONLY=cpu bash fastsw/final_eval.sh runs/final_agent.pt $RR
while pgrep -f "[f]astsw.train --name P_" > /dev/null; do sleep 15; done
echo "$(date +%H:%M) probes finished"
ONLY=gpu bash fastsw/final_eval.sh runs/final_agent.pt $RR
echo "$(date +%H:%M) repo-tool check (agent_comparison/BradleyTerry_rllib.py)"
bash fastsw/bt_repo_check.sh exported/final_agent 1200
echo "$(date +%H:%M) endgame done"
