#!/usr/bin/env python3
"""Patch cart_pendulum_demo.html with a trained policy JSON."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def patch(html_path: Path, policy_path: Path, out_path: Path):
    html = html_path.read_text()
    payload = json.loads(policy_path.read_text())
    blob = json.dumps(payload, separators=(",", ":"))
    tag = f'<script type="application/json" id="policy-data">{blob}</script>'
    patched, n = re.subn(
        r'<script type="application/json" id="policy-data">[\s\S]*?</script>',
        tag,
        html,
        count=1,
    )
    if n != 1:
        raise SystemExit("policy-data tag not found / not unique")
    out_path.write_text(patched)
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--html", default="../cart_pendulum_demo.html")
    ap.add_argument("--policy", default="out/policy_new.json")
    ap.add_argument("--out", default="../cart_pendulum_demo_new.html")
    args = ap.parse_args()
    root = Path(__file__).resolve().parent
    html = (root / args.html).resolve()
    policy = (root / args.policy).resolve()
    out = (root / args.out).resolve()
    patch(html, policy, out)


if __name__ == "__main__":
    main()
