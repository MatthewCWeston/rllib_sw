"""Follow training logs and print one compact line per eval (tagged by run) plus errors.
    python -m fastsw.watch logs/M1.log logs/M2.log"""
import json, os, sys, time
files = {p: open(p) for p in sys.argv[1:]}
for f in files.values():
    f.seek(0, os.SEEK_END)
while True:
    for p, f in files.items():
        for line in f.readlines():
            tag = os.path.basename(p).replace(".log", "")
            if line.startswith("{") and '"vs_pfsp"' in line:
                r = json.loads(line)
                ev = " ".join(f"{k[3:]} {v}(d{r.get('d_' + k[3:], 0)})" for k, v in r.items() if k.startswith("vs_"))
                print(f"[{tag}] it={r['it']} sps={r['sps']} lg={r['league']} lscore={r['league_score']} "
                      f"sp_draw={r['sp_draw']} | {ev}", flush=True)
            elif any(w in line for w in ("Traceback", "Error", "Killed", "out of memory")) and "expandable" not in line:
                print(f"[{tag}] {line.strip()[:200]}", flush=True)
    time.sleep(5)
