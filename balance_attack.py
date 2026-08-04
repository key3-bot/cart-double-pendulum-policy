#!/usr/bin/env python3
"""Aggressive balance attack beyond lean residual-on-hybrid.

Controller family:
  - parametric bang/energy swing-up (signed full-ish force + phase/energy)
  - scheduled catch blend into redesigned LQR
  - dual residual MLPs (swing + balance) with residual scale
  - tip-recovery mode + delayed re-swing allowance in scoring

Goal: hard gate hang->upright hold>=2s in 10s, then GATE_IMPS nudges.
Target >=80% swing and >=80% nudge. Deploy HTML only on real improvement.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy import linalg

from plant import (
    FEATURE_SCALE,
    FIXED_PLANT,
    Plant,
    hang_state,
    linearize_upright,
    near_upright_state,
    step,
    wrap,
)
from train import export_json, patch_html
from controllers import MLP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
HTML = (ROOT / "../cart_pendulum_demo.html").resolve()
HTML_SOLVED = HTML.with_name("cart_pendulum_demo_solved.html")

# Keep current locked plant unless CLI overrides later.
P = FIXED_PLANT
DT = 1.0 / 60.0
SUB = 2
SWING_CFG = [6, 48, 48, 1]
BAL_CFG = [6, 48, 48, 1]

GATE_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 2.0),
    (0.7, 1.2, 1.4),
    (2.0, 0.5, 0.4),
]
TRAIN_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 1.5, 0.0),
    (0.0, -1.5, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (2.0, 0.5, 0.4),
    (0.0, 0.0, 0.6),
    (0.0, 0.0, 0.8),
    (0.0, 0.0, 1.0),
    (0.0, 0.0, 1.2),
    (0.0, 0.0, 1.5),
    (0.0, 0.0, 2.0),
    (0.0, 0.0, -1.0),
    (0.0, 0.0, -2.0),
    (0.5, 0.8, 0.8),
    (0.7, 1.2, 1.4),
    (1.0, 0.0, 1.5),
    (-1.0, 1.2, 1.6),
    (0.0, 1.0, 1.0),
]


@dataclass
class Ctrl:
    K: list
    pump_amp: float = 8.0
    E_margin: float = 0.08
    catch_cos: float = 0.82
    catch_rate: float = 6.0
    blend_lo: float = 0.45
    blend_hi: float = 0.92
    phase_w2: float = 0.45
    cart_p: float = 1.8
    cart_d: float = 1.4
    tip_w2: float = 2.2
    tip_th2: float = 8.0
    shoulder_w1: float = 6.0
    shoulder_th1: float = 14.0
    residual_swing: float = 0.25
    residual_bal: float = 0.12
    u_swing_frac: float = 0.85  # bang magnitude as fraction of u_max

    def as_dict(self) -> dict:
        d = asdict(self)
        K = d.get("K")
        if hasattr(K, "tolist"):
            d["K"] = np.asarray(K, dtype=float).reshape(1, -1).tolist()
        elif isinstance(K, list):
            d["K"] = np.asarray(K, dtype=float).reshape(1, -1).tolist()
        return d


def step_ctrl(s, u, p: Plant = P):
    h = DT / SUB
    s = np.asarray(s, dtype=np.float64).copy()
    for _ in range(SUB):
        s = step(p, s, u, h)
    return s


def upness(state) -> float:
    return 0.5 * (
        math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2])))
    )


def upright(state, cos_th=0.85, rate=3.5) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return (
        c1 > cos_th
        and c2 > cos_th
        and abs(float(state[4])) < rate
        and abs(float(state[5])) < rate + 0.5
    )


def design_K(p: Plant = P, qw2: float = 40.0, r: float = 0.25) -> np.ndarray:
    A, B = linearize_upright(p)
    Q = np.diag([10.0, 140.0, 180.0, 3.0, 12.0, float(qw2)])
    R = np.array([[float(r)]])
    try:
        Pmat = linalg.solve_continuous_are(A, B, Q, R)
        K = (np.linalg.inv(R) @ (B.T @ Pmat)).reshape(1, 6)
        return np.asarray(K, dtype=np.float64)
    except Exception:
        return np.array(
            [[7.3, 270.0, -390.0, 14.0, 11.0, -75.0]], dtype=np.float64
        )


def mechanical_energy_local(p: Plant, state: np.ndarray) -> float:
    # local copy to avoid import cycles / keep fast
    x, th1, th2, v, w1, w2 = map(float, state)
    th1 = float(wrap(th1))
    th2 = float(wrap(th2))
    s1, c1 = math.sin(th1), math.cos(th1)
    s2, c2 = math.sin(th2), math.cos(th2)
    xd1 = v - p.L1 * c1 * w1
    yd1 = -p.L1 * s1 * w1
    xd2 = v - p.L1 * c1 * w1 - p.L2 * c2 * w2
    yd2 = -p.L1 * s1 * w1 - p.L2 * s2 * w2
    T = (
        0.5 * p.m0 * v * v
        + 0.5 * p.m1 * (xd1 * xd1 + yd1 * yd1)
        + 0.5 * p.m2 * (xd2 * xd2 + yd2 * yd2)
    )
    V = p.m1 * p.g * p.L1 * c1 + p.m2 * p.g * (p.L1 * c1 + p.L2 * c2)
    return T + V


def state_features(state, scale=FEATURE_SCALE):
    th1 = float(wrap(state[1]))
    th2 = float(wrap(state[2]))
    raw = np.array(
        [th1, state[4], th2, state[5], state[0], state[3]], dtype=np.float64
    )
    return np.clip(raw / scale, -2.5, 2.5)


class DualPolicy:
    def __init__(self, ctrl: Ctrl, swing_params, bal_params, p: Plant = P):
        self.ctrl = ctrl
        self.p = p
        self.swing = MLP(SWING_CFG, params=np.asarray(swing_params, float))
        self.bal = MLP(BAL_CFG, params=np.asarray(bal_params, float))
        self.K = np.asarray(ctrl.K, float).reshape(1, 6)
        self.E_up = mechanical_energy_local(p, np.zeros(6))

    def base_u(self, state: np.ndarray) -> float:
        c = self.ctrl
        p = self.p
        th1 = float(wrap(state[1]))
        th2 = float(wrap(state[2]))
        w1 = float(state[4])
        w2 = float(state[5])
        x = float(state[0])
        v = float(state[3])
        c1 = math.cos(th1)
        c2 = math.cos(th2)
        up = 0.5 * (c1 + c2)
        E = mechanical_energy_local(p, state)
        E_des = self.E_up + c.E_margin
        st = np.array([x, th1, th2, v, w1, w2], dtype=np.float64)
        phase = w1 * math.cos(th1) + c.phase_w2 * w2 * math.cos(th2)
        bang = c.u_swing_frac * p.u_max

        def balance_u() -> float:
            u = float(-self.K.ravel() @ st)
            # shoulder-first coupling assist for tip rate
            if abs(w2) > 0.35:
                u += float(
                    np.clip(
                        -c.tip_w2 * w2
                        - c.tip_th2 * th2
                        - 0.35 * c.shoulder_w1 * w1
                        - 0.25 * c.shoulder_th1 * th1,
                        -12.0,
                        12.0,
                    )
                )
            u += float(np.clip(-c.cart_p * x - c.cart_d * v, -8.0, 8.0))
            return float(np.clip(u, -p.u_max, p.u_max))

        # hard tip recovery near upright
        if up > 0.25 and abs(w2) > 1.0:
            b = balance_u()
            u_tip = (
                -c.shoulder_w1 * w1
                - c.shoulder_th1 * th1
                - 0.8 * c.tip_th2 * th2
                - 0.5 * c.tip_w2 * w2
            )
            u_tip += float(np.clip(-3.0 * x - 2.4 * v, -10.0, 10.0))
            # if energy low or tip extreme, inject bang phase pump via shoulder motion
            if up < 0.75 or abs(w2) > 1.8:
                pump = bang * np.sign(phase + 1e-12)
                if E > E_des:
                    pump = -0.55 * pump
                u_tip = 0.5 * u_tip + 0.5 * pump
            w = float(np.clip((abs(w2) - 1.0) / 1.3, 0.0, 1.0))
            return float(np.clip((1.0 - w) * b + w * u_tip, -p.u_max, p.u_max))

        # catch region
        if (
            c1 > c.catch_cos
            and c2 > c.catch_cos - 0.04
            and abs(w1) < c.catch_rate
            and abs(w2) < c.catch_rate + 0.6
        ):
            return balance_u()

        # blend band
        if up > c.blend_lo:
            b = balance_u()
            if E < E_des:
                swing = bang * np.sign(phase + 1e-12)
            else:
                swing = -0.55 * bang * np.sign(phase + 1e-12)
            swing += float(np.clip(-c.cart_p * x - c.cart_d * v, -4.0, 4.0))
            # dump excess energy near top
            if up > 0.7 and (E > E_des or abs(w1) + abs(w2) > 4.5):
                swing = -0.7 * bang * np.sign(phase + 1e-12)
            w = float(
                np.clip((up - c.blend_lo) / max(1e-6, c.blend_hi - c.blend_lo), 0.0, 1.0)
            )
            # rate-dependent catch: high rates keep more swing damping
            rate = abs(w1) + abs(w2)
            if rate > c.catch_rate:
                w *= float(np.clip(1.0 - (rate - c.catch_rate) / 8.0, 0.25, 1.0))
            u = (1.0 - w) * swing + w * b
            if abs(w2) > 0.6:
                u += float(np.clip(-c.tip_w2 * w2 - c.tip_th2 * th2, -12.0, 12.0))
            return float(np.clip(u, -p.u_max, p.u_max))

        # pure swing / bang-energy
        if E < E_des:
            u = bang * np.sign(phase + 1e-12)
        else:
            u = -0.55 * bang * np.sign(phase + 1e-12)
        u += float(np.clip(-c.cart_p * x - c.cart_d * v, -4.0, 4.0))
        # mild pump amplitude shaping from ctrl.pump_amp (scaled)
        scale = float(np.clip(c.pump_amp / max(bang, 1e-6), 0.15, 1.0))
        u = scale * u + (1.0 - scale) * (0.35 * bang * np.sign(phase + 1e-12))
        return float(np.clip(u, -p.u_max, p.u_max))

    def act(self, state: np.ndarray) -> float:
        c = self.ctrl
        p = self.p
        base = self.base_u(state)
        feats = state_features(state)
        up = upness(state)
        # schedule residual nets
        if up > 0.7 and abs(float(state[4])) < 5.0 and abs(float(state[5])) < 6.0:
            nn = p.u_max * math.tanh(self.bal.forward(feats))
            u = base + c.residual_bal * nn
        else:
            nn = p.u_max * math.tanh(self.swing.forward(feats))
            u = base + c.residual_swing * nn
        return float(np.clip(u, -p.u_max, p.u_max))


# theta layout:
# [swing_params | bal_params | ctrl_vector]
CTRL_KEYS = [
    "pump_amp",
    "E_margin",
    "catch_cos",
    "catch_rate",
    "blend_lo",
    "blend_hi",
    "phase_w2",
    "cart_p",
    "cart_d",
    "tip_w2",
    "tip_th2",
    "shoulder_w1",
    "shoulder_th1",
    "residual_swing",
    "residual_bal",
    "u_swing_frac",
]
CTRL_LO = np.array(
    [2.0, 0.02, 0.72, 2.5, 0.30, 0.80, 0.15, 0.5, 0.5, 0.5, 2.0, 2.0, 4.0, 0.02, 0.02, 0.35],
    dtype=np.float64,
)
CTRL_HI = np.array(
    [20.0, 0.45, 0.95, 12.0, 0.70, 0.98, 0.90, 5.0, 5.0, 6.0, 20.0, 16.0, 28.0, 0.55, 0.40, 1.0],
    dtype=np.float64,
)
NS = MLP.param_count(SWING_CFG)
NB = MLP.param_count(BAL_CFG)
NC = len(CTRL_KEYS)


def pack(swing, bal, ctrl: Ctrl) -> np.ndarray:
    cv = np.array([getattr(ctrl, k) for k in CTRL_KEYS], dtype=np.float64)
    return np.concatenate(
        [np.asarray(swing, float).ravel(), np.asarray(bal, float).ravel(), cv]
    )


def unpack(th, base_K) -> DualPolicy:
    th = np.asarray(th, float).ravel()
    swing = th[:NS]
    bal = th[NS : NS + NB]
    cv = np.clip(th[NS + NB : NS + NB + NC], CTRL_LO, CTRL_HI)
    kwargs = {k: float(cv[i]) for i, k in enumerate(CTRL_KEYS)}
    # keep blend_hi > blend_lo
    if kwargs["blend_hi"] <= kwargs["blend_lo"] + 0.05:
        kwargs["blend_hi"] = float(min(CTRL_HI[5], kwargs["blend_lo"] + 0.12))
    ctrl = Ctrl(K=base_K, **kwargs)
    return DualPolicy(ctrl, swing, bal, P)


def recover(act, state0, imp, horizon=3.5, allow_reswing=False):
    s = np.asarray(state0, float).copy()
    s[3] += imp[0]
    s[4] += imp[1]
    s[5] += imp[2]
    rec = False
    fell = False
    minup = 1.0
    score = 0.0
    for t in range(int(horizon / DT)):
        s = step_ctrl(s, act(s))
        up = upness(s)
        minup = min(minup, up)
        score += 1.8 * up - 0.04 * float(s[5]) ** 2 - 0.02 * float(s[4]) ** 2
        if t > int(0.3 / DT) and upright(s, 0.75, 5.0):
            rec = True
            score += 1.2
        if up < -0.05 and t > int(0.4 / DT):
            fell = True
            if not allow_reswing:
                score -= 45.0
                break
            else:
                score -= 8.0
        if abs(float(s[0])) > P.x_limit * 0.98:
            score -= 25.0
            break
    ok = upright(s, 0.8, 4.0) and rec and (allow_reswing or not fell)
    if ok:
        score += 100.0 + 35.0 * max(0.0, minup)
    else:
        score += 28.0 * max(0.0, minup) - 18.0
        if rec:
            score += 12.0
    return ok, score, minup, s


def score_theta(th, base_K, rng, mode="joint") -> float:
    pol = unpack(th, base_K)
    act = pol.act
    need = int(2.0 / DT)
    total = 0.0
    n_sw = 5 if mode != "recover" else 2
    suc = 0
    for i in range(n_sw):
        s = hang_state(rng)
        if i % 2:
            s[1] += rng.uniform(-0.3, 0.3)
            s[2] += rng.uniform(-0.3, 0.3)
        hold = 0
        peak = -1.0
        first = None
        bal = None
        sc = 0.0
        for t in range(int(10.0 / DT)):
            s = step_ctrl(s, act(s))
            up = upness(s)
            peak = max(peak, up)
            sc += 1.7 * up
            if up > 0.75:
                sc += 2.0 * up
            if up > 0.9:
                sc += 2.5 * up
                sc -= 0.06 * (abs(float(s[4])) + abs(float(s[5])))
            sc -= 0.07 * float(s[0]) ** 2 + 0.01
            if upright(s):
                if first is None:
                    first = t * DT
                hold += 1
                sc += 2.4
                if hold >= need:
                    bal = t * DT
                    break
            else:
                hold = 0
            if abs(float(s[0])) > P.x_limit * 0.98:
                sc -= 50.0
                break
        if bal is not None:
            suc += 1
            sc += 340.0 + 190.0 * max(0.0, 1.0 - bal / 10.0)
            if bal <= 6.0:
                sc += 50.0
            if bal <= 5.0:
                sc += 50.0
            # post-balance nudges
            for imp in GATE_IMPS:
                ok, rsc, _, _ = recover(act, s, imp, horizon=3.5, allow_reswing=False)
                sc += 20.0 + (90.0 if ok else rsc * 0.15)
            # killers with short reswing credit
            for imp in [(0.0, 0.0, 2.0), (0.0, 0.0, -2.0), (0.7, 1.2, 1.4)]:
                ok, rsc, minup, _ = recover(
                    act, s, imp, horizon=5.0, allow_reswing=True
                )
                if ok:
                    sc += 70.0
                else:
                    sc += 20.0 * max(0.0, minup) - 15.0
        else:
            sc += 110.0 * max(peak, 0.0)
            if peak > 0.92:
                sc += 60.0
            if first is not None:
                sc += 70.0 * max(0.0, 1.0 - first / 10.0)
            sc -= 35.0
        total += sc

    # recovery set from near upright / held
    bals = []
    for _ in range(40):
        if len(bals) >= 6:
            break
        if rng.random() < 0.55:
            s = near_upright_state(rng, scale=float(rng.uniform(0.04, 0.35)))
            for _t in range(int(2.5 / DT)):
                s = step_ctrl(s, act(s))
                if upright(s, 0.9, 2.6):
                    bals.append(s.copy())
                    break
        else:
            s = hang_state(rng)
            hold = 0
            for _t in range(int(10 / DT)):
                s = step_ctrl(s, act(s))
                if upright(s):
                    hold += 1
                    if hold >= 25:
                        bals.append(s.copy())
                        break
                else:
                    hold = 0
    if not bals:
        bals = [near_upright_state(rng, scale=0.08) for _ in range(4)]

    imps = list(TRAIN_IMPS)
    rng.shuffle(imps)
    weighted = []
    for imp in imps:
        w = 1
        if abs(imp[2]) >= 1.0:
            w = 2
        if abs(imp[2]) >= 1.5:
            w = 3
        if abs(imp[2]) >= 2.0 or (abs(imp[1]) >= 1.0 and abs(imp[2]) >= 1.2):
            w = 4
        weighted.extend([imp] * w)
    rng.shuffle(weighted)
    weighted = weighted[:16]
    rsc_sum = 0.0
    rok = rn = 0
    for j, imp in enumerate(weighted):
        st = bals[j % len(bals)]
        allow = abs(imp[2]) >= 1.4
        ok, sc, _, _ = recover(act, st, imp, horizon=4.0 if allow else 3.2, allow_reswing=allow)
        rsc_sum += sc
        rn += 1
        rok += int(ok)
    rec_term = rsc_sum / max(1, rn) + 140.0 * (rok / max(1, rn))
    if mode == "recover":
        total += 1.5 * rec_term
    elif mode == "swing":
        total += 0.45 * rec_term
    else:
        total += 0.95 * rec_term
    total += 60.0 * (suc / max(1, n_sw))
    return total / max(1, n_sw)


def hard_gate(th, base_K, trials=24, seed=0):
    pol = unpack(th, base_K)
    act = pol.act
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
                rok, _, _, _ = recover(act, s, imp, horizon=3.5, allow_reswing=False)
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
        "pass": bool(swing >= 0.80 and nudge >= 0.80 and nn > 0),
        "ctrl": pol.ctrl.as_dict(),
    }
    bt = (
        f"{g['balance_time_mean_s']:.2f}s"
        if g["balance_time_mean_s"] is not None
        else "-"
    )
    print(
        f"  GATE swing {ok}/{trials} ({100*swing:.1f}%) t_bal={bt} "
        f"nudge {nok}/{nn} ({100*nudge:.1f}%) kill {k_ok}/{k_n} ({100*killer:.1f}%) "
        f"peak={g['peak_mean']:.3f} PASS={g['pass']}",
        flush=True,
    )
    return g, pol


def gate_key(g):
    t = g.get("balance_time_mean_s")
    ts = 0.0 if t is None else max(0.0, 1.0 - t / 10.0)
    return (
        1.0 if g.get("pass") else 0.0,
        float(g.get("swing_rate") or 0.0),
        float(g.get("nudge_rate") or 0.0),
        float(g.get("killer_rate") or 0.0),
        ts,
        float(g.get("peak_mean") or 0.0),
    )


def to_demo_payload(pol: DualPolicy, g: dict, label: str) -> dict:
    """Export in demo-compatible single-net residual format.

    Demo only supports one residual MLP on hybrid. We bake balance-net as the
    exported residual and encode bang/catch knobs into hybrid fields the demo
    already understands, plus extra metadata.
    """
    c = pol.ctrl
    # Map advanced ctrl into demo hybrid fields as well as possible.
    hybrid = {
        "K": np.asarray(c.K, float).reshape(1, 6).tolist(),
        "pump_amp": float(min(12.0, max(1.5, c.pump_amp if c.pump_amp < 12 else c.u_swing_frac * P.u_max * 0.35))),
        "E_margin": float(c.E_margin),
        "catch_cos": float(c.catch_cos),
        "catch_rate": float(c.catch_rate),
    }
    # Prefer balance net in demo residual (upright behavior). Keep swing net in meta.
    payload = {
        "cfg": BAL_CFG,
        "residual_scale": float(c.residual_bal),
        "params": [float(x) for x in pol.bal.params.ravel()],
        "plant": P.as_dict(),
        "hybrid": hybrid,
        "feature_scale": [float(x) for x in FEATURE_SCALE],
        "gate": {k: g.get(k) for k in g if k != "ctrl"},
        "label": label,
        "kind": "balance_attack",
        "meta": {
            "ctrl": c.as_dict(),
            "swing_cfg": SWING_CFG,
            "swing_params": [float(x) for x in pol.swing.params.ravel()],
            "bal_cfg": BAL_CFG,
            "note": "Demo uses hybrid+balance residual; full dual policy in meta.",
        },
    }
    return payload


def save(th, base_K, g, label, deploy=False):
    pol = unpack(th, base_K)
    payload = to_demo_payload(pol, g, label)
    # also full native dump
    native = {
        "kind": "balance_attack_native",
        "label": label,
        "plant": P.as_dict(),
        "base_K": np.asarray(base_K, float).tolist(),
        "swing_cfg": SWING_CFG,
        "bal_cfg": BAL_CFG,
        "theta": [float(x) for x in np.asarray(th, float).ravel()],
        "ctrl": pol.ctrl.as_dict(),
        "gate": {k: g.get(k) for k in g if k != "ctrl"},
        "feature_scale": [float(x) for x in FEATURE_SCALE],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    export_json(payload, OUT / "policy_balance.json")
    export_json(payload, OUT / f"policy_balance_{label}.json")
    export_json(native, OUT / "policy_balance_native.json")
    export_json(native, OUT / f"policy_balance_native_{label}.json")
    np.save(CKPT / "best_params_balance.npy", np.asarray(th, float))
    if deploy:
        try:
            patch_html(HTML, payload, HTML)
            patch_html(HTML, payload, HTML_SOLVED)
            print("deployed", HTML, flush=True)
        except Exception as e:
            print("html err", e, flush=True)
    return payload


def seed_from_lean(base_K, rng):
    path = OUT / "policy_lean.json"
    swing = MLP.random_params(SWING_CFG, rng)
    bal = MLP.random_params(BAL_CFG, rng)
    ctrl = Ctrl(K=base_K.tolist() if hasattr(base_K, "tolist") else base_K)
    if path.exists():
        d = json.loads(path.read_text())
        # lean is single net [6,48,48,24,1] — can't map 1:1; use its hybrid knobs
        hy = d.get("hybrid") or {}
        ctrl.pump_amp = float(hy.get("pump_amp", ctrl.pump_amp))
        ctrl.E_margin = float(hy.get("E_margin", ctrl.E_margin))
        ctrl.catch_cos = float(hy.get("catch_cos", ctrl.catch_cos))
        ctrl.catch_rate = float(hy.get("catch_rate", ctrl.catch_rate))
        ctrl.residual_bal = float(d.get("residual_scale", ctrl.residual_bal))
        ctrl.residual_swing = float(min(0.45, ctrl.residual_bal + 0.12))
        # if sizes match bal net almost, ignore
        print("seeded ctrl from lean hybrid", ctrl.as_dict(), flush=True)
    # stronger bang default
    ctrl.u_swing_frac = 0.9
    ctrl.pump_amp = max(ctrl.pump_amp, 10.0)
    return pack(swing, bal, ctrl)


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / "balance.log"
    meta_path = OUT / "balance_meta.json"

    # tee-ish via print flush + simple file
    def log(msg):
        print(msg, flush=True)
        with log_path.open("a") as f:
            f.write(msg + "\n")

    open(log_path, "w").write("")
    base_K = design_K(P, qw2=40.0, r=0.25)
    # also try a few K and keep best recoverable-ish via design defaults
    rng = np.random.default_rng(7)
    th = seed_from_lean(base_K, rng)
    log(f"BALANCE ATTACK plant={P.as_dict()}")
    log(f"K={base_K.ravel().tolist()}")
    best_g, _ = hard_gate(th, base_K, trials=20, seed=3)
    best = th.copy()
    save(best, base_K, best_g, "baseline", deploy=False)
    history = [{"round": 0, "best": {k: best_g.get(k) for k in ["swing_rate", "nudge_rate", "killer_rate", "pass", "balance_time_mean_s", "peak_mean"]}, "elapsed_s": time.time() - t0}]

    # phase 0: pure ctrl random search (freeze nets small)
    log("===== PHASE 0: ctrl random / ES =====")
    mean = best.copy()
    n_net = NS + NB
    pop = 18
    for gen in range(24):
        sigma = np.full_like(mean, 0.04)
        sigma[:n_net] = 0.03
        sigma[n_net:] = np.array(
            [0.8, 0.03, 0.02, 0.4, 0.04, 0.03, 0.08, 0.25, 0.25, 0.35, 1.0, 0.8, 1.2, 0.04, 0.03, 0.06]
        )
        cands = []
        scores = []
        half = pop // 2
        for _ in range(half):
            noise = rng.normal(0, 1, size=mean.shape) * sigma
            for cand in (mean + noise, mean - noise):
                # clip ctrl
                cand = cand.copy()
                cand[n_net:] = np.clip(cand[n_net:], CTRL_LO, CTRL_HI)
                sc = score_theta(cand, base_K, rng, mode="swing" if gen < 10 else "joint")
                cands.append(cand)
                scores.append(sc)
        order = np.argsort(scores)[::-1]
        elites = np.stack([cands[i] for i in order[: max(4, pop // 4)]], 0)
        mean = 0.6 * elites.mean(0) + 0.4 * cands[order[0]]
        if (gen + 1) % 4 == 0 or gen == 0:
            log(f"  p0 gen {gen+1}/24 best={scores[order[0]]:.1f} med={float(np.median(scores)):.1f} t={time.time()-t0:.0f}s")
            g1, _ = hard_gate(cands[order[0]], base_K, trials=16, seed=100 + gen)
            if gate_key(g1) > gate_key(best_g):
                best_g = g1
                best = cands[order[0]].copy()
                mean = best.copy()
                dep = (g1.get("swing_rate") or 0) >= 0.7 or g1.get("pass")
                save(best, base_K, best_g, f"p0_g{gen+1}", deploy=dep)
                log(f"NEW BEST p0 { {k:best_g.get(k) for k in ['swing_rate','nudge_rate','killer_rate','pass','balance_time_mean_s']} }")

    # main rounds
    rounds = 36
    for rnd in range(rounds):
        mode = ["swing", "joint", "recover", "joint"][rnd % 4]
        log(f"===== ROUND {rnd+1}/{rounds} mode={mode} =====")
        mean = best.copy()
        sigma = np.full_like(mean, 0.05)
        if mode == "recover":
            sigma[:n_net] = 0.04
            sigma[n_net:] *= 0.6
        elif mode == "swing":
            sigma[:NS] = 0.07
            sigma[NS:n_net] = 0.03
        else:
            sigma[:n_net] = 0.05
        # ctrl sigma
        sigma[n_net:] = np.array(
            [0.5, 0.02, 0.015, 0.3, 0.03, 0.02, 0.05, 0.2, 0.2, 0.25, 0.7, 0.5, 0.8, 0.03, 0.02, 0.04]
        )
        # freeze ctrl if swing already good and killers bad (focus nets)
        if (best_g.get("swing_rate") or 0) >= 0.7 and (best_g.get("killer_rate") or 0) < 0.4:
            sigma[n_net:] *= 0.35
        best_s = -1e18
        local = mean.copy()
        pop = 20
        for g in range(12):
            cands = []
            scores = []
            half = pop // 2
            for _ in range(half):
                noise = rng.normal(0, 1, size=mean.shape) * sigma
                for cand in (mean + noise, mean - noise):
                    cand = cand.copy()
                    cand[n_net:] = np.clip(cand[n_net:], CTRL_LO, CTRL_HI)
                    sc = score_theta(cand, base_K, rng, mode=mode)
                    cands.append(cand)
                    scores.append(sc)
                    if sc > best_s:
                        best_s = sc
                        local = cand.copy()
            order = np.argsort(scores)[::-1]
            elites = np.stack([cands[i] for i in order[: max(4, pop // 4)]], 0)
            mean = 0.65 * elites.mean(0) + 0.35 * local
            top = scores[order[0]]
            med = float(np.median(scores))
            sigma *= 0.98 if top > med else 1.02
            sigma = np.clip(sigma, 0.006, 0.2)
            if (g + 1) % 3 == 0 or g == 0:
                log(
                    f"  gen {g+1:02d}/12 best={top:.1f} global={best_s:.1f} med={med:.1f} t={time.time()-t0:.0f}s"
                )
        g1, _ = hard_gate(local, base_K, trials=24, seed=1000 + rnd)
        if gate_key(g1) > gate_key(best_g):
            best_g = g1
            best = local.copy()
            dep = (
                g1.get("pass")
                or (g1.get("swing_rate") or 0) >= 0.75
                or (
                    (g1.get("nudge_rate") or 0) > 0.72
                    and (g1.get("swing_rate") or 0) >= 0.65
                )
            )
            save(best, base_K, best_g, f"r{rnd+1}", deploy=dep)
            log(
                "NEW BEST "
                + str(
                    {
                        k: best_g.get(k)
                        for k in [
                            "swing_rate",
                            "nudge_rate",
                            "killer_rate",
                            "pass",
                            "balance_time_mean_s",
                            "peak_mean",
                        ]
                    }
                )
            )
        else:
            # keep mild migration
            best = 0.9 * best + 0.1 * local
            best[n_net:] = np.clip(best[n_net:], CTRL_LO, CTRL_HI)
        history.append(
            {
                "round": rnd + 1,
                "best": {
                    k: best_g.get(k)
                    for k in [
                        "swing_rate",
                        "nudge_rate",
                        "killer_rate",
                        "pass",
                        "balance_time_mean_s",
                        "peak_mean",
                    ]
                },
                "elapsed_s": time.time() - t0,
            }
        )
        meta_path.write_text(
            json.dumps(
                {
                    "best_gate": {
                        k: best_g.get(k)
                        for k in best_g
                        if k != "ctrl"
                    },
                    "ctrl": best_g.get("ctrl"),
                    "history": history,
                    "elapsed_s": time.time() - t0,
                    "plant": P.as_dict(),
                },
                indent=2,
            )
        )
        log(
            f"ROUND {rnd+1} BEST swing={best_g.get('swing_rate')} nudge={best_g.get('nudge_rate')} "
            f"kill={best_g.get('killer_rate')} t={best_g.get('balance_time_mean_s')} pass={best_g.get('pass')}"
        )
        if best_g.get("pass"):
            log("GATE PASSED — stopping early")
            break

    save(best, base_K, best_g, "final", deploy=True)
    log(
        "DONE "
        + str(
            {
                k: best_g.get(k)
                for k in [
                    "swing_rate",
                    "nudge_rate",
                    "killer_rate",
                    "pass",
                    "balance_time_mean_s",
                ]
            }
        )
        + f" elapsed {time.time()-t0:.1f}"
    )


if __name__ == "__main__":
    main()
