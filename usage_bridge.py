#!/usr/bin/env python3
"""usage_bridge.py: let Claude see its own claude.ai plan usage.

Claude Code passes your plan usage only to the status line command, not to
Claude and not to hooks. The usage covers the 5-hour and weekly windows, with
percent used and reset time. This script carries those numbers across:

  statusline  Use as the status line command. Saves the `rate_limits` block to
              ~/.claude/usage/rate_limits.json and prints a short usage segment,
              after the output of your own status line if you pass
              --passthrough "<your command>".
  hook        Use as a SessionStart / PostToolUse hook. Adds a short, factual
              usage note to Claude's context at session start, when a window
              crosses a threshold or resets, and every --heartbeat minutes.
              Otherwise it prints nothing. It skips subagents and never blocks.
  show        Prints the latest numbers, for you or for Claude through Bash.

Limitations:
  * Only claude.ai subscription sessions get these numbers, and only after the
    first API response. API-key, cloud-provider, Team and Enterprise sessions
    don't get them.
  * `claude -p` runs have no status line, so the file isn't updated in them.
    The hook stays silent when the snapshot is older than --max-age.
  * Usage is account-wide and shared with claude.ai chats, so a snapshot is a
    floor: other activity may have used more since.
  * Model-specific weekly caps (shown in /usage) aren't in the payload.

No dependencies beyond the Python 3 standard library.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime

USAGE_DIR = os.path.expanduser(os.environ.get("CLAUDE_USAGE_DIR", "~/.claude/usage"))
SNAPSHOT = os.path.join(USAGE_DIR, "rate_limits.json")
STATE_DIR = os.path.join(USAGE_DIR, "hook-state")

LABELS = {"five_hour": "5-hour", "seven_day": "weekly", "spend_limit": "spend"}
ORDER = ["five_hour", "seven_day", "spend_limit"]
CONTEXT_EVENTS = {"SessionStart", "PostToolUse", "UserPromptSubmit"}


# --------------------------------------------------------------------------- io

def read_json(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def atomic_write_json(path, obj):
    d = os.path.dirname(path)
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".tmp-")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


# ----------------------------------------------------------------- formatting

def ordered_keys(d):
    return [k for k in ORDER if k in d] + sorted(k for k in d if k not in ORDER)


def fmt_duration(seconds):
    s = max(0, int(seconds))
    days, rem = divmod(s, 86400)
    hours, rem = divmod(rem, 3600)
    minutes = rem // 60
    if days:
        return f"{days}d{hours}h"
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m"


def fmt_clock(ts, now):
    dt = datetime.fromtimestamp(ts)
    return dt.strftime("%H:%M") if ts - now < 20 * 3600 else dt.strftime("%a %H:%M")


def effective_windows(windows, now):
    """Usage per window, treating a window whose reset time has passed as reset."""
    out = {}
    for key, w in (windows or {}).items():
        try:
            pct = float(w["used_percentage"])
            reset = int(w["resets_at"])
        except (KeyError, TypeError, ValueError):
            continue
        expired = reset <= now
        out[key] = {"pct": 0.0 if expired else pct, "resets_at": reset, "expired": expired}
    return out


def describe(eff, now):
    parts = []
    for key in ordered_keys(eff):
        w = eff[key]
        label = LABELS.get(key, key)
        if w["expired"]:
            parts.append(f"{label} window reset at {fmt_clock(w['resets_at'], now)}, "
                         f"new figure not reported yet")
        else:
            parts.append(f"{label} window {w['pct']:.0f}% used, resets "
                         f"{fmt_clock(w['resets_at'], now)} (in {fmt_duration(w['resets_at'] - now)})")
    return "; ".join(parts)


def short_segment(eff, now):
    bits = []
    for key in ordered_keys(eff):
        w = eff[key]
        tag = {"five_hour": "5h", "seven_day": "wk"}.get(key, key)
        if w["expired"]:
            bits.append(f"{tag}:reset")
        else:
            bits.append(f"{tag}:{w['pct']:.0f}% ({fmt_clock(w['resets_at'], now)})")
    return " ".join(bits)


# ------------------------------------------------------------------ commands

def cmd_statusline(args):
    raw = sys.stdin.read()
    try:
        data = json.loads(raw) if raw.strip() else {}
    except ValueError:
        data = {}
    now = time.time()

    reported = {}
    for key, w in (data.get("rate_limits") or {}).items():
        if isinstance(w, dict) and "used_percentage" in w and "resets_at" in w:
            reported[key] = {"used_percentage": w["used_percentage"],
                             "resets_at": w["resets_at"], "captured_at": int(now)}

    snap = read_json(SNAPSHOT) or {}
    windows = dict(snap.get("windows") or {})
    if reported:
        # Claude Code drops a window from the payload once its reset time passes;
        # keep the old entry so readers can tell that it has reset.
        windows.update(reported)
        try:
            atomic_write_json(SNAPSHOT, {"captured_at": int(now), "windows": windows})
        except OSError:
            pass

    segment = short_segment(effective_windows(windows, now), now)
    prefix = ""
    if args.passthrough:
        try:
            prefix = subprocess.run(args.passthrough, shell=True, input=raw, text=True,
                                    capture_output=True, timeout=5).stdout.rstrip("\n")
        except (OSError, subprocess.SubprocessError):
            prefix = ""
    if prefix and segment:
        print(f"{prefix}  {segment}")
    else:
        print(prefix or segment)
    return 0


def band_of(pct, thresholds):
    band = 0
    for t in thresholds:
        if pct >= t:
            band = t
    return band


def prune_state(now, max_age_days=7):
    try:
        for name in os.listdir(STATE_DIR):
            p = os.path.join(STATE_DIR, name)
            if now - os.path.getmtime(p) > max_age_days * 86400:
                os.unlink(p)
    except OSError:
        pass


def cmd_hook(args):
    try:
        inp = json.load(sys.stdin)
    except ValueError:
        return 0
    event = inp.get("hook_event_name") or ""
    if event not in CONTEXT_EVENTS:
        return 0
    if inp.get("agent_id") and not args.include_subagents:
        return 0

    snap = read_json(SNAPSHOT)
    now = time.time()
    if not snap or not snap.get("windows"):
        return 0
    if now - float(snap.get("captured_at", 0)) > args.max_age * 60:
        return 0  # status line isn't feeding us (e.g. a `claude -p` run): stay quiet
    eff = effective_windows(snap["windows"], now)
    if not eff:
        return 0

    thresholds = sorted({float(t) for t in args.thresholds.split(",") if t.strip()})
    sid = "".join(c for c in str(inp.get("session_id") or "default") if c.isalnum() or c in "-_")
    state_path = os.path.join(STATE_DIR, f"{sid or 'default'}.json")
    state = read_json(state_path) or {}
    prev = state.get("bands") or {}

    reasons, bands = [], {}
    for key in ordered_keys(eff):
        label = LABELS.get(key, key)
        band = band_of(eff[key]["pct"], thresholds)
        bands[key] = band
        if key not in prev:
            continue
        if band > prev[key]:
            reasons.append(f"The {label} window passed {band:g}% used")
        elif band < prev[key]:
            reasons.append(f"The {label} window has reset")

    due = now - float(state.get("last_injected", 0)) >= args.heartbeat * 60
    inject = event == "SessionStart" or not state or bool(reasons) or due

    new_state = {"bands": bands, "last_injected": now if inject else state.get("last_injected", 0)}
    try:
        atomic_write_json(state_path, new_state)
    except OSError:
        pass
    if event == "SessionStart":
        prune_state(now)
    if not inject:
        return 0

    text = (f"Claude plan usage as of {fmt_clock(snap['captured_at'], now)} "
            f"(account-wide): {describe(eff, now)}.")
    if reasons:
        text += " " + ". ".join(reasons) + "."
    print(json.dumps({"hookSpecificOutput": {"hookEventName": event,
                                             "additionalContext": text}}))
    return 0


def cmd_show(args):
    snap = read_json(SNAPSHOT)
    if args.json:
        print(json.dumps(snap or {}, indent=2))
        return 0
    if not snap or not snap.get("windows"):
        print("No usage snapshot yet. The status line writes one after the first API "
              "response of an interactive claude.ai session.")
        return 0
    now = time.time()
    age = fmt_duration(now - float(snap.get("captured_at", now)))
    print(f"Plan usage as of {fmt_clock(snap['captured_at'], now)} ({age} ago):")
    eff = effective_windows(snap["windows"], now)
    for key in ordered_keys(eff):
        w = eff[key]
        label = LABELS.get(key, key)
        if w["expired"]:
            print(f"  {label:7s}: reset at {fmt_clock(w['resets_at'], now)} (new figure not reported yet)")
        else:
            print(f"  {label:7s}: {w['pct']:.0f}% used, resets {fmt_clock(w['resets_at'], now)} "
                  f"(in {fmt_duration(w['resets_at'] - now)})")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("statusline", help="status line command: save usage, print a segment")
    s.add_argument("--passthrough", help="your existing status line command; its output comes first")

    h = sub.add_parser("hook", help="SessionStart/PostToolUse hook: add usage notes to Claude's context")
    h.add_argument("--thresholds", default="50,75,85,95",
                   help="percent-used levels that trigger a note (default 50,75,85,95)")
    h.add_argument("--heartbeat", type=float, default=60,
                   help="minutes between routine notes (default 60)")
    h.add_argument("--max-age", type=float, default=60,
                   help="ignore snapshots older than this many minutes (default 60)")
    h.add_argument("--include-subagents", action="store_true",
                   help="also add notes inside subagents")

    sh = sub.add_parser("show", help="print the latest usage snapshot")
    sh.add_argument("--json", action="store_true", help="print the raw snapshot")

    args = ap.parse_args()
    try:
        return {"statusline": cmd_statusline, "hook": cmd_hook, "show": cmd_show}[args.cmd](args)
    except Exception as exc:  # a hook or status line must never break the session
        print(f"usage_bridge: {exc}", file=sys.stderr)
        return 0


if __name__ == "__main__":
    sys.exit(main())
