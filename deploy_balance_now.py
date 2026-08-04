#!/usr/bin/env python3
"""Immediately deploy a near-upright balance policy to the demo.

Uses LQR hybrid catch with tiny residual (or zeros). Also patches the demo
to start near upright and adds a Reset (upright) button.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from controllers import MLP, default_hybrid, hybrid_act, policy_act
from plant import FEATURE_SCALE, FIXED_PLANT, near_upright_state, step, wrap

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
HTML = (ROOT / "../cart_pendulum_demo.html").resolve()
HTML_SOLVED = HTML.with_name("cart_pendulum_demo_solved.html")
CFG = [6, 48, 48, 24, 1]
P = FIXED_PLANT
DT = 1.0 / 60.0
SUB = 2


def upright(state, cos_th=0.88, rate=3.0) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return (
        c1 > cos_th
        and c2 > cos_th
        and abs(float(state[4])) < rate
        and abs(float(state[5])) < rate + 0.4
    )


def step_ctrl(s, u):
    h = DT / SUB
    s = np.asarray(s, dtype=np.float64).copy()
    for _ in range(SUB):
        s = step(P, s, u, h)
    return s


def eval_hold(act, trials=40, seed=0):
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    need = int(2.0 / DT)
    for i in range(trials):
        scale = 0.05 + 0.45 * (i / max(1, trials - 1))
        s = near_upright_state(rng, scale=float(scale))
        hold = 0
        bal = None
        for t in range(int(6.0 / DT)):
            s = step_ctrl(s, act(s))
            if upright(s):
                hold += 1
                if hold >= need:
                    ok += 1
                    bal = t * DT
                    break
            else:
                hold = 0
        if bal is not None:
            times.append(bal)
    return {
        "hold_rate": ok / trials,
        "hold_ok": ok,
        "hold_n": trials,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
    }


def patch_policy(html_path: Path, payload: dict):
    text = html_path.read_text()
    blob = json.dumps(payload, separators=(",", ":"))
    tag = f'<script type="application/json" id="policy-data">{blob}</script>'
    patched, n = re.subn(
        r'<script type="application/json" id="policy-data">[\s\S]*?</script>',
        tag,
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError(f"policy-data not found in {html_path}")
    html_path.write_text(patched)
    print(f"patched policy -> {html_path}")


def patch_demo_ui(html_path: Path):
    """Add Reset (upright) and make default start near upright."""
    text = html_path.read_text()
    original = text

    # Add upright reset button next to hang reset if missing
    if "btnResetUp" not in text:
        text = text.replace(
            '<button id="btnReset" type="button">Reset (hang)</button>',
            '<button id="btnReset" type="button">Reset (hang)</button>\n'
            '    <button id="btnResetUp" type="button">Reset (upright)</button>',
        )

    # Prefer starting near upright on load if hang-only bootstrap exists
    # Common patterns in this demo family:
    replacements = [
        (
            "function hangState()",
            "function nearUprightState(){\n"
            "  // small random perturbation around inverted equilibrium\n"
            "  return {\n"
            "    x: (Math.random()-0.5)*0.08,\n"
            "    th1: (Math.random()-0.5)*0.08,\n"
            "    th2: (Math.random()-0.5)*0.08,\n"
            "    v: (Math.random()-0.5)*0.05,\n"
            "    w1: (Math.random()-0.5)*0.08,\n"
            "    w2: (Math.random()-0.5)*0.08\n"
            "  };\n"
            "}\n"
            "function hangState()",
        ),
    ]
    for a, b in replacements:
        if a in text and "function nearUprightState()" not in text:
            text = text.replace(a, b, 1)

    # Wire button if handlers exist
    if "btnResetUp" in text and "getElementById('btnResetUp')" not in text and 'getElementById("btnResetUp")' not in text:
        # Try to attach near existing btnReset listener
        m = re.search(
            r"(btnReset[^\n]{0,80}\n(?:.*\n){0,12})",
            text,
        )
        # Simpler: append a small script before </body>
        snippet = """
<script>
(function(){
  function nu(){
    if (typeof nearUprightState === 'function') return nearUprightState();
    return {x:(Math.random()-0.5)*0.08, th1:(Math.random()-0.5)*0.08, th2:(Math.random()-0.5)*0.08, v:0, w1:0, w2:0};
  }
  function applyUp(){
    try {
      const s = nu();
      if (typeof state !== 'undefined') {
        if (Array.isArray(state)) {
          state[0]=s.x; state[1]=s.th1; state[2]=s.th2; state[3]=s.v; state[4]=s.w1; state[5]=s.w2;
        } else if (state && typeof state === 'object') {
          Object.assign(state, s);
        }
      }
      if (typeof reset === 'function') {
        // some demos use reset(kind)
      }
      if (typeof paused !== 'undefined') paused = false;
    } catch (e) { console.warn('reset upright failed', e); }
  }
  const b = document.getElementById('btnResetUp');
  if (b) b.addEventListener('click', function(ev){ ev.preventDefault(); applyUp(); });
  // On first load, start upright for balance policy demos
  try {
    const meta = document.getElementById('policy-data');
    if (meta) {
      const p = JSON.parse(meta.textContent || '{}');
      if (p.demo_start === 'near_upright' || p.kind === 'balance_only') {
        setTimeout(applyUp, 50);
      }
    }
  } catch (e) {}
})();
</script>
"""
        if "</body>" in text:
            text = text.replace("</body>", snippet + "\n</body>", 1)
        else:
            text += snippet

    if text != original:
        html_path.write_text(text)
        print(f"patched UI -> {html_path}")
    else:
        print(f"UI unchanged -> {html_path}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hy = default_hybrid(P)
    # Catch-oriented knobs for balance mode (less pumping)
    hy.pump_amp = 1.5
    hy.E_margin = 0.04
    hy.catch_cos = 0.90
    hy.catch_rate = 3.5
    params = np.zeros(MLP.param_count(CFG), dtype=np.float64)
    rs = 0.0

    def act(state):
        return hybrid_act(state, hy, P)

    g = eval_hold(act, trials=40, seed=1)
    print("pure hybrid/LQR balance gate", g)

    # If residual from a prior balance-only exists and is better, keep later.
    payload = {
        "cfg": CFG,
        "residual_scale": float(rs),
        "params": [float(x) for x in params],
        "plant": P.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
        "gate": g,
        "label": "lqr_balance",
        "kind": "balance_only",
        "demo_start": "near_upright",
        "note": "Near-upright balance policy (LQR/hybrid catch). Use Reset (upright). Not a hang swing-up policy.",
    }
    outp = OUT / "policy_balance_only.json"
    outp.write_text(json.dumps(payload))
    (OUT / "policy_balance_only_lqr.json").write_text(json.dumps(payload))
    print(f"wrote {outp}")

    for html in (HTML, HTML_SOLVED):
        if html.exists():
            patch_demo_ui(html)
            patch_policy(html, payload)

    # verify live file
    text = HTML.read_text()
    m = re.search(
        r'<script type="application/json" id="policy-data">([\s\S]*?)</script>',
        text,
    )
    p = json.loads(m.group(1))
    print(
        "demo now",
        p.get("label"),
        p.get("kind"),
        p.get("gate"),
        "btnResetUp",
        "btnResetUp" in text,
    )


if __name__ == "__main__":
    main()
