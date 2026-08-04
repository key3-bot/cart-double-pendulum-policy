#!/usr/bin/env python3
"""Whip-phase swing-up for cart–double pendulum.

Strategy (creative, physics-aware):
  1) COLLAPSE — fold links toward collinear hanging so energy isn't wasted
     fighting a floppy tip.
  2) WHIP PUMP — bang-coast energy injection phased on shoulder velocity and
     collinearity; when links are nearly straight, cart force couples into
     BOTH joints (a "bullwhip" impulse).
  3) SHAPE — keep relative angle small while pumping so the double pendulum
     behaves like a long single link until high energy.
  4) CATCH — hand off to existing tip-aware hybrid LQR + residual MLP once
     near upright with manageable rates.

Physics note (unchanged wall): at upright, cart force has ~0 direct tip (w2)
authority. Whip helps *reach* the catch window faster/more reliably; tip
killers still need shoulder-first recovery.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, hybrid_act, policy_act
from plant import (
    FEATURE_SCALE,
    FIXED_PLANT,
    Plant,
    clip,
    hang_state,
    mechanical_energy,
    near_upright_state,
    step,
    wrap,
)
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]
P = FIXED_PLANT
DT = 1.0 / 60.0
SUB = 2


@dataclass
class WhipConfig:
    """Tunable whip / shape / catch thresholds."""

    pump_amp: float = 9.5
    coast_frac: float = 0.18  # fraction of cycle with reduced force
    shape_gain: float = 6.5  # pull tip toward collinear with shoulder
    shape_rate: float = 1.8
    collinear_cos: float = 0.82  # when |th2-th1| small enough to whip hard
    whip_boost: float = 1.35  # extra amp when collinear + phase aligned
    E_margin: float = 0.12
    catch_cos: float = 0.78
    catch_rate: float = 8.5
    cart_soft: float = 2.8  # cart centering during pump
    cart_hard: float = 5.5
    fold_gain: float = 4.0  # early collapse of relative angle
    residual_scale: float = 0.12
    # blend residual only near catch / balance
    residual_up_gate: float = 0.45


def step_ctrl(s, u, p: Plant = P):
    h = DT / SUB
    s = np.asarray(s, dtype=np.float64).copy()
    for _ in range(SUB):
        s = step(p, s, u, h)
    return s


def upright(state, cos_th=0.85, rate=3.5) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return (
        c1 > cos_th
        and c2 > cos_th
        and abs(float(state[4])) < rate
        and abs(float(state[5])) < rate + 0.5
    )


def upness(state) -> float:
    return 0.5 * (
        math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2])))
    )


def whip_act(
    state: np.ndarray,
    whip: WhipConfig,
    hy: HybridConfig,
    mlp: MLP | None = None,
    p: Plant = P,
) -> float:
    """Full whip + hybrid catch controller."""
    th1 = float(wrap(state[1]))
    th2 = float(wrap(state[2]))
    w1 = float(state[4])
    w2 = float(state[5])
    x = float(state[0])
    v = float(state[3])
    c1 = math.cos(th1)
    c2 = math.cos(th2)
    up = 0.5 * (c1 + c2)
    E = mechanical_energy(p, state)
    E_up = mechanical_energy(p, np.zeros(6))
    E_des = E_up + whip.E_margin

    # relative shape: 0 => collinear (same absolute angle)
    dth = float(wrap(th2 - th1))
    dw = w2 - w1
    collinear = math.cos(dth)  # 1 = straight

    # --- CATCH / BALANCE: reuse tip-aware hybrid ---
    if (
        c1 > whip.catch_cos
        and c2 > whip.catch_cos - 0.05
        and abs(w1) < whip.catch_rate
        and abs(w2) < whip.catch_rate + 0.8
    ) or (up > 0.72 and abs(w1) < whip.catch_rate + 1.5 and abs(w2) < whip.catch_rate + 2.0):
        u = hybrid_act(state, hy, p)
        if mlp is not None and up > whip.residual_up_gate:
            feats = np.array(
                [
                    clip(th1 / FEATURE_SCALE[0], -2.5, 2.5),
                    clip(w1 / FEATURE_SCALE[1], -2.5, 2.5),
                    clip(th2 / FEATURE_SCALE[2], -2.5, 2.5),
                    clip(w2 / FEATURE_SCALE[3], -2.5, 2.5),
                    clip(x / FEATURE_SCALE[4], -2.5, 2.5),
                    clip(v / FEATURE_SCALE[5], -2.5, 2.5),
                ],
                dtype=np.float64,
            )
            nn_u = p.u_max * math.tanh(mlp.forward(feats))
            u = float(clip(u + whip.residual_scale * nn_u, -p.u_max, p.u_max))
        return u

    # Near-upright blend (same idea as hybrid mid zone)
    if up > 0.55 and abs(w1) < whip.catch_rate + 2.0 and abs(w2) < whip.catch_rate + 2.5:
        u_hy = hybrid_act(state, hy, p)
        # still shape if flailing
        shape = -whip.shape_gain * dth - whip.shape_rate * dw
        w = float(clip((up - 0.55) / 0.30, 0.0, 1.0))
        u = (1.0 - w) * (0.55 * u_hy + 0.45 * float(clip(shape, -p.u_max, p.u_max))) + w * u_hy
        u += float(clip(-whip.cart_hard * 0.35 * x - 1.6 * v, -4.0, 4.0))
        return float(clip(u, -p.u_max, p.u_max))

    # --- SWING / WHIP ---
    # Phase: prefer shoulder motion that raises the chain. cos(th) ~ 0 at hang
    # sides; sign(w1*cos(th1)) classic energy pump. Add tip contribution when
    # collinear so the whip crack is phase-locked.
    phase = w1 * math.cos(th1) + 0.55 * collinear * w2 * math.cos(th2)
    # Early episode: if very folded wrong way and low energy, collapse first
    if E < E_up - 0.5 and abs(dth) > 0.9 and up < -0.2:
        # fold tip toward shoulder line while mild cart centering
        u = -whip.fold_gain * dth - 1.2 * dw
        u += float(clip(-1.2 * x - 1.0 * v, -2.0, 2.0))
        return float(clip(u, -p.u_max, p.u_max))

    # Base bang-bang energy pump
    sphase = 1.0 if phase >= 0.0 else -1.0
    amp = whip.pump_amp
    if collinear >= whip.collinear_cos and abs(phase) > 0.15:
        amp *= whip.whip_boost
    if E < E_des:
        u_pump = amp * sphase
    else:
        # dump excess / coast
        u_pump = -0.55 * amp * sphase

    # Coast window: when phase is near zero (turnaround), reduce force so shape
    # corrections dominate — cleaner whip tip.
    if abs(phase) < whip.coast_frac * (1.0 + abs(w1)):
        u_pump *= 0.25

    # Shape torque via cart: drive relative angle toward 0 (collinear)
    # When hanging, cart accel couples into both joints; shaping keeps whip.
    u_shape = -whip.shape_gain * dth - whip.shape_rate * dw
    # Stronger shape when not collinear and still low
    shape_w = float(clip(1.0 - collinear, 0.0, 1.0))
    if up < 0.2:
        shape_w = min(1.0, shape_w + 0.25)

    u = (1.0 - 0.45 * shape_w) * u_pump + (0.45 * shape_w) * float(
        clip(u_shape, -p.u_max, p.u_max)
    )

    # Cart rail management — soft during pump, harder near walls
    wall = abs(x) / max(p.x_limit, 1e-6)
    c_gain = whip.cart_soft + (whip.cart_hard - whip.cart_soft) * float(clip((wall - 0.45) / 0.4, 0, 1))
    u += float(clip(-c_gain * x - 1.35 * v, -6.0, 6.0))

    # If about to hit rail hard, bias phase dump
    if abs(x) > 0.85 * p.x_limit and x * u > 0:
        u = -0.7 * abs(u) * (1.0 if x > 0 else -1.0)

    return float(clip(u, -p.u_max, p.u_max))


def load_champion(path: Path | None = None):
    path = path or (OUT / "policy_champion_79.json")
    if not path.exists():
        path = OUT / "policy_lean_final.json"
    d = json.loads(path.read_text())
    hy = HybridConfig(**{k: d["hybrid"][k] for k in ("K", "pump_amp", "E_margin", "catch_cos", "catch_rate")})
    mlp = MLP(d.get("cfg") or CFG, params=np.asarray(d["params"], dtype=np.float64))
    rs = float(d.get("residual_scale", 0.15))
    return d, hy, mlp, rs


def make_act(whip: WhipConfig, hy: HybridConfig, mlp: MLP):
    def act(s):
        return whip_act(s, whip, hy, mlp, P)

    return act


GATE_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 2.0),
    (0.7, 1.2, 1.4),
    (2.0, 0.5, 0.4),
]


def recover(act, state, imp, hold_s=2.0, max_s=6.0):
    s = np.asarray(state, dtype=np.float64).copy()
    s[3] += imp[0]
    s[4] += imp[1]
    s[5] += imp[2]
    need = int(hold_s / DT)
    hold = 0
    peak = -1.0
    for t in range(int(max_s / DT)):
        s = step_ctrl(s, act(s))
        peak = max(peak, upness(s))
        if upright(s, 0.88, 3.2):
            hold += 1
            if hold >= need:
                return True, 100.0, peak
        else:
            hold = 0
        if abs(float(s[0])) > P.x_limit * 0.98:
            return False, -40.0, peak
    return False, 40.0 * max(0.0, peak) - 15.0, peak


def hard_gate(act, trials=24, seed=0):
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    peaks = []
    nok = nn = 0
    k_ok = k_n = 0
    need = int(2.0 / DT)
    for _i in range(trials):
        s = hang_state(rng)
        hold = 0
        bal = None
        peak = -1.0
        for t in range(int(10.0 / DT)):
            s = step_ctrl(s, act(s))
            peak = max(peak, upness(s))
            if upright(s):
                hold += 1
                if hold >= need:
                    ok += 1
                    bal = t * DT
                    break
            else:
                hold = 0
        peaks.append(peak)
        if bal is not None:
            times.append(bal)
            for imp in GATE_IMPS:
                rok, _, _ = recover(act, s, imp)
                nn += 1
                nok += int(rok)
                if abs(imp[2]) >= 1.4:
                    k_n += 1
                    k_ok += int(rok)
    swing = ok / trials
    nudge = (nok / nn) if nn else 0.0
    killer = (k_ok / k_n) if k_n else 0.0
    g = {
        "swing_rate": swing,
        "swing_ok": ok,
        "swing_n": trials,
        "nudge_rate": nudge,
        "nudge_ok": nok,
        "nudge_n": nn,
        "killer_rate": killer,
        "killer_ok": k_ok,
        "killer_n": k_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": swing >= 0.80 and nudge >= 0.80 and nn > 0,
    }
    bt = f"{g['balance_time_mean_s']:.2f}s" if g["balance_time_mean_s"] is not None else "-"
    print(
        f"GATE swing {ok}/{trials} ({100*swing:.1f}%) t_bal={bt} "
        f"nudge {nok}/{nn} ({100*nudge:.1f}%) kill {k_ok}/{k_n} ({100*killer:.1f}%) "
        f"peak={g['peak_mean']:.3f} PASS={g['pass']}",
        flush=True,
    )
    return g


def swing_score(act, rng, n=12):
    total = 0.0
    for _ in range(n):
        s = hang_state(rng)
        peak = -1.0
        bal = None
        hold = 0
        need = int(2.0 / DT)
        for t in range(int(10.0 / DT)):
            s = step_ctrl(s, act(s))
            peak = max(peak, upness(s))
            if upright(s):
                hold += 1
                if hold >= need:
                    bal = t * DT
                    break
            else:
                hold = 0
            if abs(float(s[0])) > P.x_limit * 0.98:
                total -= 30.0
                break
        if bal is not None:
            total += 300.0 + 180.0 * max(0.0, 1.0 - bal / 10.0)
            if bal <= 6.0:
                total += 50.0
            if bal <= 5.0:
                total += 40.0
        else:
            total += 110.0 * max(0.0, peak)
            if peak > 0.9:
                total += 40.0
    return total / n


def pack_whip(w: WhipConfig) -> np.ndarray:
    return np.array(
        [
            w.pump_amp,
            w.coast_frac,
            w.shape_gain,
            w.shape_rate,
            w.collinear_cos,
            w.whip_boost,
            w.E_margin,
            w.catch_cos,
            w.catch_rate,
            w.cart_soft,
            w.cart_hard,
            w.fold_gain,
            w.residual_scale,
        ],
        dtype=np.float64,
    )


def unpack_whip(v: np.ndarray) -> WhipConfig:
    v = np.asarray(v, dtype=np.float64)
    return WhipConfig(
        pump_amp=float(np.clip(v[0], 4.0, 16.0)),
        coast_frac=float(np.clip(v[1], 0.05, 0.45)),
        shape_gain=float(np.clip(v[2], 1.0, 14.0)),
        shape_rate=float(np.clip(v[3], 0.2, 6.0)),
        collinear_cos=float(np.clip(v[4], 0.55, 0.95)),
        whip_boost=float(np.clip(v[5], 1.0, 2.2)),
        E_margin=float(np.clip(v[6], 0.02, 0.45)),
        catch_cos=float(np.clip(v[7], 0.70, 0.92)),
        catch_rate=float(np.clip(v[8], 3.0, 12.0)),
        cart_soft=float(np.clip(v[9], 1.0, 6.0)),
        cart_hard=float(np.clip(v[10], 3.0, 10.0)),
        fold_gain=float(np.clip(v[11], 1.0, 10.0)),
        residual_scale=float(np.clip(v[12], 0.02, 0.35)),
    )


def tune(hy: HybridConfig, mlp: MLP, gens=18, pop=16, seed=1):
    rng = np.random.default_rng(seed)
    base = pack_whip(WhipConfig(residual_scale=0.12))
    sigma = np.array([1.2, 0.06, 1.0, 0.4, 0.06, 0.12, 0.04, 0.03, 0.8, 0.5, 0.7, 0.8, 0.04])
    best_th = base.copy()
    best_sc = -1e18
    history = []
    t0 = time.time()
    for g in range(1, gens + 1):
        cands = [best_th]
        for _ in range(pop - 1):
            cands.append(best_th + rng.normal(0.0, 1.0, size=best_th.shape) * sigma)
        scores = []
        for th in cands:
            w = unpack_whip(th)
            act = make_act(w, hy, mlp)
            sc = swing_score(act, rng, n=10)
            # light recovery regularizer from near upright
            s0 = near_upright_state(rng, scale=0.15)
            rok = 0
            for imp in [(0.0, 0.0, 1.0), (1.2, 0.0, 0.0), (0.0, 2.0, 0.0)]:
                ok, _, _ = recover(act, s0, imp, hold_s=1.5, max_s=5.0)
                rok += int(ok)
            sc += 25.0 * rok
            scores.append(sc)
        order = np.argsort(scores)[::-1]
        elite = [cands[i] for i in order[: max(2, pop // 4)]]
        best_i = int(order[0])
        if scores[best_i] > best_sc:
            best_sc = float(scores[best_i])
            best_th = np.asarray(cands[best_i], dtype=np.float64).copy()
        # shrink noise slowly
        sigma *= 0.97
        # re-center sigma from elite spread
        em = np.std(np.stack(elite, axis=0), axis=0) + 1e-6
        sigma = 0.7 * sigma + 0.3 * em
        history.append({"gen": g, "best": best_sc, "mean_top": float(np.mean([scores[i] for i in order[:3]]))})
        print(f"gen {g:02d} best_sc={best_sc:.1f} top3={history[-1]['mean_top']:.1f} amp={unpack_whip(best_th).pump_amp:.2f}", flush=True)
        if g % 4 == 0 or g == gens:
            act = make_act(unpack_whip(best_th), hy, mlp)
            hard_gate(act, trials=16, seed=100 + g)
    print(f"tune done in {time.time()-t0:.1f}s best_sc={best_sc:.1f}")
    return unpack_whip(best_th), best_sc, history


def export_policy(whip: WhipConfig, hy: HybridConfig, champ: dict, gate: dict, label="whip"):
    # Demo HTML still runs hybridAct+residual; we embed whip knobs and a flag
    # so the HTML can use whip path when present. Also store hybrid catch gains.
    payload = {
        "cfg": champ.get("cfg") or CFG,
        "residual_scale": float(whip.residual_scale),
        "params": champ["params"],
        "plant": P.as_dict(),
        "hybrid": hy.as_dict(),
        "whip": asdict(whip),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
        "gate": gate,
        "label": label,
        "kind": "whip_phase",
        "strategy": {
            "name": "whip-phase",
            "summary": "collapse→collinear bang-coast whip pump→tip-aware LQR catch+residual",
        },
    }
    OUT.mkdir(parents=True, exist_ok=True)
    export_json(payload, OUT / "policy_whip.json")
    export_json(payload, OUT / f"policy_whip_{label}.json")
    return payload


def patch_demo_for_whip(html_path: Path, payload: dict, out_path: Path | None = None):
    """Patch policy-data and inject whipAct into the demo JS if missing."""
    text = html_path.read_text()
    blob = json.dumps(payload, separators=(",", ":"))
    new_tag = f'<script type="application/json" id="policy-data">{blob}</script>'
    import re

    patched, n = re.subn(
        r'<script type="application/json" id="policy-data">[\s\S]*?</script>',
        new_tag,
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError("policy-data tag missing")

    if "function whipAct" not in patched:
        whip_js = r'''
// --- Whip-phase swing-up (injected) ---
const WH = (POLICY && POLICY.whip) ? POLICY.whip : {
  pump_amp: 9.5, coast_frac: 0.18, shape_gain: 6.5, shape_rate: 1.8,
  collinear_cos: 0.82, whip_boost: 1.35, E_margin: 0.12,
  catch_cos: 0.78, catch_rate: 8.5, cart_soft: 2.8, cart_hard: 5.5,
  fold_gain: 4.0, residual_scale: 0.12, residual_up_gate: 0.45
};

function whipAct(state) {
  const th1 = wrap(state[1]), th2 = wrap(state[2]);
  const w1 = state[4], w2 = state[5], x = state[0], v = state[3];
  const c1 = Math.cos(th1), c2 = Math.cos(th2);
  const up = 0.5 * (c1 + c2);
  const E = mechanicalEnergy(state);
  const E_des = E_UP + WH.E_margin;
  let dth = wrap(th2 - th1);
  const dw = w2 - w1;
  const collinear = Math.cos(dth);

  if ((c1 > WH.catch_cos && c2 > WH.catch_cos - 0.05 && Math.abs(w1) < WH.catch_rate && Math.abs(w2) < WH.catch_rate + 0.8)
      || (up > 0.72 && Math.abs(w1) < WH.catch_rate + 1.5 && Math.abs(w2) < WH.catch_rate + 2.0)) {
    let u = hybridAct(state);
    if (up > (WH.residual_up_gate || 0.45)) {
      const nnU = nnForward(stateToFeatures(state));
      u = clip(u + (WH.residual_scale || residualScale) * nnU, -P.u_max, P.u_max);
    }
    return u;
  }

  if (up > 0.55 && Math.abs(w1) < WH.catch_rate + 2.0 && Math.abs(w2) < WH.catch_rate + 2.5) {
    const uHy = hybridAct(state);
    const shape = -WH.shape_gain * dth - WH.shape_rate * dw;
    const w = clip((up - 0.55) / 0.30, 0, 1);
    let u = (1 - w) * (0.55 * uHy + 0.45 * clip(shape, -P.u_max, P.u_max)) + w * uHy;
    u += clip(-WH.cart_hard * 0.35 * x - 1.6 * v, -4, 4);
    return clip(u, -P.u_max, P.u_max);
  }

  const phase = w1 * Math.cos(th1) + 0.55 * collinear * w2 * Math.cos(th2);
  if (E < E_UP - 0.5 && Math.abs(dth) > 0.9 && up < -0.2) {
    let u = -WH.fold_gain * dth - 1.2 * dw;
    u += clip(-1.2 * x - 1.0 * v, -2, 2);
    return clip(u, -P.u_max, P.u_max);
  }

  const sphase = phase >= 0 ? 1 : -1;
  let amp = WH.pump_amp;
  if (collinear >= WH.collinear_cos && Math.abs(phase) > 0.15) amp *= WH.whip_boost;
  let uPump = (E < E_des) ? amp * sphase : -0.55 * amp * sphase;
  if (Math.abs(phase) < WH.coast_frac * (1 + Math.abs(w1))) uPump *= 0.25;

  const uShape = -WH.shape_gain * dth - WH.shape_rate * dw;
  let shapeW = clip(1 - collinear, 0, 1);
  if (up < 0.2) shapeW = Math.min(1, shapeW + 0.25);
  let u = (1 - 0.45 * shapeW) * uPump + 0.45 * shapeW * clip(uShape, -P.u_max, P.u_max);

  const wall = Math.abs(x) / P.x_limit;
  const cGain = WH.cart_soft + (WH.cart_hard - WH.cart_soft) * clip((wall - 0.45) / 0.4, 0, 1);
  u += clip(-cGain * x - 1.35 * v, -6, 6);
  if (Math.abs(x) > 0.85 * P.x_limit && x * u > 0) u = -0.7 * Math.abs(u) * (x > 0 ? 1 : -1);
  return clip(u, -P.u_max, P.u_max);
}

function policyAct(state) {
  // Prefer whip-phase when knobs present
  if (POLICY && POLICY.kind === 'whip_phase' && POLICY.whip) return whipAct(state);
  const nnU = nnForward(stateToFeatures(state));
  const baseU = hybridAct(state);
  return clip(baseU + residualScale * nnU, -P.u_max, P.u_max);
}
'''
        # Replace existing policyAct definition with whip-aware stack.
        # First inject whipAct before policyAct if needed.
        if "function policyAct(state)" in patched:
            # Remove old policyAct and insert full whip block before hybrid or replace policyAct
            patched2, n2 = re.subn(
                r"function policyAct\(state\) \{[\s\S]*?\n\}",
                "/* policyAct replaced by whip injection below */\nfunction __old_policyAct_removed(){}",
                patched,
                count=1,
            )
            if n2 != 1:
                # try inject before manualAct
                patched2 = patched
            # place whip_js before manualAct if present, else before policyAct remnant
            if "function manualAct" in patched2:
                patched2 = patched2.replace("function manualAct", whip_js + "\nfunction manualAct", 1)
            else:
                patched2 = patched2 + "\n" + whip_js
            patched = patched2
        else:
            patched = patched + "\n" + whip_js

    dest = out_path or html_path
    dest.write_text(patched)
    print(f"patched whip demo -> {dest} ({dest.stat().st_size} bytes)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gens", type=int, default=14)
    ap.add_argument("--pop", type=int, default=14)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--deploy", action="store_true")
    ap.add_argument("--no-tune", action="store_true")
    args = ap.parse_args()
    if args.quick:
        args.gens = 6
        args.pop = 10

    champ, hy, mlp, rs = load_champion()
    print("loaded champion residual; hybrid catch_cos", hy.catch_cos, "rs", rs)

    if args.no_tune:
        whip = WhipConfig(residual_scale=min(0.18, rs + 0.02))
    else:
        whip, sc, hist = tune(hy, mlp, gens=args.gens, pop=args.pop, seed=args.seed)
        print("tuned whip", asdict(whip), "score", sc)

    act = make_act(whip, hy, mlp)
    gate = hard_gate(act, trials=24, seed=0)
    # second seed for stability read
    gate2 = hard_gate(act, trials=24, seed=7)
    gate_avg = {
        **gate,
        "swing_rate": 0.5 * (gate["swing_rate"] + gate2["swing_rate"]),
        "nudge_rate": 0.5 * (gate["nudge_rate"] + gate2["nudge_rate"]),
        "seed0": gate,
        "seed7": gate2,
    }
    payload = export_policy(whip, hy, champ, gate_avg, label="final")
    (OUT / "whip_meta.json").write_text(json.dumps({"whip": asdict(whip), "gate": gate_avg}, indent=2))

    html = (ROOT / "../cart_pendulum_demo.html").resolve()
    if args.deploy or True:
        patch_demo_for_whip(html, payload, html)
        patch_demo_for_whip(html, payload, html.with_name("cart_pendulum_demo_whip.html"))
        # also solved alias
        patch_demo_for_whip(html, payload, html.with_name("cart_pendulum_demo_solved.html"))
    print("DONE", json.dumps({k: gate_avg[k] for k in ("swing_rate", "nudge_rate", "balance_time_mean_s", "pass", "peak_mean")}))


if __name__ == "__main__":
    main()
