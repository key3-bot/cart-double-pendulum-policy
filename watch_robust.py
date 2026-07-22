#!/usr/bin/env python3
"""Background watcher: when robust training finishes or gate passes, deploy if needed."""
import json, time, subprocess
from pathlib import Path
ROOT = Path("/home/node/.openclaw/workspace/cart_pendulum")
OUT = ROOT / "out"
meta = OUT / "train_gp_robust_meta.json"
status = OUT / "robust_watch_status.json"
log = OUT / "train_gp_robust.log"
pidfile = OUT / "train_gp_robust.pid"

def running():
    if not pidfile.exists():
        return False
    try:
        pid = int(pidfile.read_text().strip())
        Path(f"/proc/{pid}").stat()
        return True
    except Exception:
        return False

last = None
while True:
    st = {"ts": time.time(), "running": running()}
    if meta.exists():
        try:
            d = json.loads(meta.read_text())
            st["best_gate"] = d.get("best_gate")
            st["rounds"] = len(d.get("history") or [])
            if d.get("history"):
                st["last"] = d["history"][-1]
        except Exception as e:
            st["meta_err"] = str(e)
    if log.exists():
        try:
            lines = log.read_text().splitlines()
            st["log_tail"] = lines[-8:]
            st["log_lines"] = len(lines)
        except Exception:
            pass
    status.write_text(json.dumps(st, indent=2, default=float))
    if not running() and meta.exists():
        break
    time.sleep(30)
print("watch done")
