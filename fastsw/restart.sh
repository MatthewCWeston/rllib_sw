#!/bin/bash
# Restart a training run from its latest.pt with the arguments saved in runs/<name>/args.json (code updates).
# Kills the run right after a checkpoint save, then relaunches with --resume. Optional overrides after the name.
#   bash fastsw/restart.sh <name> [hours] [extra train.py args...]
set -e
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
NAME=$1; HOURS=${2:-15}; shift; shift || true
if pgrep -f "[f]astsw.train --name $NAME " > /dev/null; then
  until a=$(( $(date +%s) - $(stat -c %Y runs/$NAME/latest.pt) )); [ $a -ge 2 ] && [ $a -le 20 ]; do sleep 1; done
  pkill -f "[f]astsw.train --name $NAME "
  sleep 4
fi
ARGS=$(python3 - "$NAME" "$HOURS" << 'PY'
import json, sys, shlex
name, hours = sys.argv[1], sys.argv[2]
a = json.load(open(f"runs/{name}/args.json"))
a["resume"] = f"runs/{name}"; a["hours"] = float(hours); a["seed"] = int(a["seed"]) + 1000
out = []
for k, v in a.items():
    if k == "name" or v is None or v is False:
        continue
    flag = "--" + k.replace("_", "-")
    if v is True:
        out.append(flag)
    elif isinstance(v, list):
        out += [flag] + [str(x) for x in v]
    else:
        out += [flag, str(v)]
print(" ".join(shlex.quote(x) for x in out))
PY
)
eval "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python -m fastsw.train --name $NAME $ARGS $* >> logs/$NAME.log 2>&1 &"
echo "restarted $NAME: $ARGS $*"
