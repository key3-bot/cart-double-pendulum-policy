#!/usr/bin/env python3
"""Robustness eval: swing-up+balance under time budget + nudge survival
on slightly perturbed masses/lengths for the deployed policy.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, policy_act
from plant import DEFAULT_PLANT, FEATURE_SCALE, Plant, hang_state, step, wrap

ROOT = Path(__file__).resolve().parent
POLICY_PATH = ROOT / "out" / "policy_gp_dyna.json"
OUT_PATH = ROOT / "out" / "robustness_report.json"

DT = 1.0 / 60.0
SUBSTEPS = 2
H = DT / SUBSTEPS
MAX_SECONDS = 10.0
HOLD_SECONDS = 2.0
NUDGE_HOLD = 3.0
UP_COS = 0.85
UP_RATE = 3.0


def load_policy(path: Path):
    d = json.loads(path.read_text())
    hy = HybridConfig(
        **{
            k: d["hybrid"][k]
            for k in ("K", "pump_amp", "E_margin", "catch_cos", "catch_rate")
        }
    )
    mlp = MLP(list(d["cfg"]), params=np.asarray(d["params"], dtype=np.float64))
    residual_scale = float(d.get("residual_scale", 0.35))
    feature_scale = np.asarray(d.get("feature_scale", FEATURE_SCALE), dtype=np.float64)
    plant_d = d.get("plant") or {}
    base = DEFAULT_PLANT
    if plant_d:
        merged = base.as_dict()
        for k, v in plant_d.items():
            if k in merged:
                merged[k] = v
        base = Plant(**merged)
    return hy, mlp, residual_scale, feature_scale, base, d


def is_upright(state, cos_th=UP_COS, rate=UP_RATE) -> bool:
    th1 = float(wrap(state[1]))
    th2 = float(wrap(state[2]))
    w1 = float(state[4])
    w2 = float(state[5])
    return (
        math.cos(th1) > cos_th
        and math.cos(th2) > cos_th
        and abs(w1) < rate
        and abs(w2) < rate + 0.5
        and abs(float(state[0])) < 2.2
    )


def uprightness(state) -> float:
    return 0.5 * (
        math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2])))
    )


def run_ctrl(p, state, hy, mlp, residual_scale, feature_scale, u_override=None):
    if u_override is None:
        u = policy_act(state, hy, mlp, residual_scale, p, feature_scale)
    else:
        u = float(u_override)
    for _ in range(SUBSTEPS):
        state = step(p, state, u, H)
    return state, u


def swingup_balance(p, hy, mlp, residual_scale, feature_scale, rng, max_s=MAX_SECONDS, hold_s=HOLD_SECONDS):
    state = hang_state(rng)
    steps = int(max_s / DT)
    hold_need = int(hold_s / DT)
    hold = 0
    first_up = None
    peak_up = -1.0
    for t in range(steps):
        state, _ = run_ctrl(p, state, hy, mlp, residual_scale, feature_scale)
        up = uprightness(state)
        peak_up = max(peak_up, up)
        if is_upright(state):
            if first_up is None:
                first_up = t * DT
            hold += 1
            if hold >= hold_need:
                return {
                    "success": True,
                    "t_first_up_s": first_up,
                    "t_balanced_s": t * DT,
                    "peak_up": peak_up,
                    "final_up": up,
                    "final_x": float(state[0]),
                    "state": state.copy(),
                }
        else:
            hold = 0
    return {
        "success": False,
        "t_first_up_s": first_up,
        "t_balanced_s": None,
        "peak_up": peak_up,
        "final_up": uprightness(state),
        "final_x": float(state[0]),
        "state": state.copy(),
    }


def nudge_survival(p, hy, mlp, residual_scale, feature_scale, state0, nudges, hold_s=NUDGE_HOLD):
    results = []
    for name, impulse in nudges:
        state = np.asarray(state0, dtype=np.float64).copy()
        state[3] += impulse[0]
        state[4] += impulse[1]
        state[5] += impulse[2]
        steps = int(hold_s / DT)
        fell = False
        min_up = 1.0
        recovered = False
        recover_t = None
        up = uprightness(state)
        for t in range(steps):
            state, _ = run_ctrl(p, state, hy, mlp, residual_scale, feature_scale)
            up = uprightness(state)
            min_up = min(min_up, up)
            ok = is_upright(state, cos_th=0.75, rate=5.0)
            if t > int(0.4 / DT) and ok:
                recovered = True
                if recover_t is None:
                    recover_t = t * DT
            if up < 0.0 and t > int(0.5 / DT):
                fell = True
                break
        end_ok = is_upright(state, cos_th=0.8, rate=4.0) and recovered and not fell
        results.append({
            "name": name,
            "impulse": list(map(float, impulse)),
            "success": bool(end_ok),
            "recovered": bool(recovered),
            "recover_t_s": recover_t,
            "min_up": float(min_up),
            "final_up": float(up),
            "final_x": float(state[0]),
        })
    return results


def make_plants(base: Plant):
    specs = [
        ("nominal", {}),
        ("m1+10%", {"m1": base.m1 * 1.10}),
        ("m1-10%", {"m1": base.m1 * 0.90}),
        ("m2+10%", {"m2": base.m2 * 1.10}),
        ("m2-10%", {"m2": base.m2 * 0.90}),
        ("L1+8%", {"L1": base.L1 * 1.08}),
        ("L1-8%", {"L1": base.L1 * 0.92}),
        ("L2+8%", {"L2": base.L2 * 1.08}),
        ("L2-8%", {"L2": base.L2 * 0.92}),
        ("m1+8%_L1+5%", {"m1": base.m1 * 1.08, "L1": base.L1 * 1.05}),
        ("m2+8%_L2+5%", {"m2": base.m2 * 1.08, "L2": base.L2 * 1.05}),
        ("both_m+7%", {"m1": base.m1 * 1.07, "m2": base.m2 * 1.07}),
        ("both_L-6%", {"L1": base.L1 * 0.94, "L2": base.L2 * 0.94}),
        ("light_tip", {"m2": base.m2 * 0.85, "L2": base.L2 * 1.06}),
        ("heavy_tip", {"m2": base.m2 * 1.15, "L2": base.L2 * 0.94}),
    ]
    return [(name, replace(base, **kw) if kw else base) for name, kw in specs]


def main():
    hy, mlp, residual_scale, feature_scale, base, raw = load_policy(POLICY_PATH)
    plants = make_plants(base)
    nudges = [
        ("cart+1.2", (1.2, 0.0, 0.0)),
        ("cart-1.2", (-1.2, 0.0, 0.0)),
        ("link1+2.0", (0.0, 2.0, 0.0)),
        ("link1-2.0", (0.0, -2.0, 0.0)),
        ("link2+2.0", (0.0, 0.0, 2.0)),
        ("tip_combo", (0.6, 1.2, 1.5)),
        ("hard_cart+2.0", (2.0, 0.5, 0.3)),
    ]
    trials = 5
    report = {
        "policy": str(POLICY_PATH),
        "max_seconds": MAX_SECONDS,
        "hold_seconds": HOLD_SECONDS,
        "nudge_hold_s": NUDGE_HOLD,
        "trials_per_plant": trials,
        "plants": [],
        "summary": {},
    }
    t0 = time.time()
    swing_ok = swing_n = nudge_ok = nudge_n = under_10 = 0
    print(f"policy={POLICY_PATH}")
    print(f"base plant={base.as_dict()}")
    print(f"budget: swing-up+balance hold {HOLD_SECONDS}s within {MAX_SECONDS}s; trials={trials}")
    print("=" * 72)
    for pname, plant in plants:
        rng = np.random.default_rng(abs(hash(pname)) % (2**32))
        trial_rows = []
        bal_times = []
        n_success = 0
        plant_nudge_ok = 0
        plant_nudge_n = 0
        for i in range(trials):
            su = swingup_balance(plant, hy, mlp, residual_scale, feature_scale, rng)
            swing_n += 1
            if su["success"]:
                swing_ok += 1
                n_success += 1
                bal_times.append(su["t_balanced_s"])
                if su["t_balanced_s"] is not None and su["t_balanced_s"] <= 10.0:
                    under_10 += 1
                nr = nudge_survival(plant, hy, mlp, residual_scale, feature_scale, su["state"], nudges)
                for r in nr:
                    plant_nudge_n += 1
                    nudge_n += 1
                    if r["success"]:
                        plant_nudge_ok += 1
                        nudge_ok += 1
            else:
                nr = []
            trial_rows.append({
                "trial": i,
                "swing": {k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in su.items() if k != "state"},
                "nudges": nr,
            })
        row = {
            "name": pname,
            "plant": plant.as_dict(),
            "swing_success": n_success,
            "swing_trials": trials,
            "swing_rate": n_success / trials,
            "balance_time_mean_s": float(np.mean(bal_times)) if bal_times else None,
            "balance_time_max_s": float(np.max(bal_times)) if bal_times else None,
            "balance_time_min_s": float(np.min(bal_times)) if bal_times else None,
            "all_under_10s": bool(bal_times) and all(t <= 10.0 for t in bal_times) and n_success == trials,
            "nudge_success": plant_nudge_ok,
            "nudge_trials": plant_nudge_n,
            "nudge_rate": (plant_nudge_ok / plant_nudge_n) if plant_nudge_n else None,
            "trials": trial_rows,
        }
        report["plants"].append(row)
        bt = f"{row['balance_time_mean_s']:.2f}s" if row["balance_time_mean_s"] is not None else "-"
        nr_s = f"{row['nudge_rate']*100:.0f}%" if row["nudge_rate"] is not None else "-"
        print(f"{pname:16s} swing {n_success}/{trials}  t_bal_mean={bt:>6}  under10={row['all_under_10s']}  nudge {plant_nudge_ok}/{plant_nudge_n} ({nr_s})")
    report["summary"] = {
        "swing_success_rate": swing_ok / max(1, swing_n),
        "swing_success": swing_ok,
        "swing_trials": swing_n,
        "under_10s_successes": under_10,
        "nudge_success_rate": nudge_ok / max(1, nudge_n),
        "nudge_success": nudge_ok,
        "nudge_trials": nudge_n,
        "elapsed_s": time.time() - t0,
        "plants_all_swing_under_10": sum(1 for p in report["plants"] if p["all_under_10s"]),
        "plants_total": len(report["plants"]),
    }
    OUT_PATH.write_text(json.dumps(report, indent=2, default=float))
    print("=" * 72)
    s = report["summary"]
    print(f"OVERALL swing {s['swing_success']}/{s['swing_trials']} ({100*s['swing_success_rate']:.1f}%)  plants all-under-10s: {s['plants_all_swing_under_10']}/{s['plants_total']}  nudge {s['nudge_success']}/{s['nudge_trials']} ({100*s['nudge_success_rate']:.1f}%)  elapsed {s['elapsed_s']:.1f}s")
    print(f"wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
