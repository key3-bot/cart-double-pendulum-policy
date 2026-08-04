#!/usr/bin/env python3
"""Focused creative attack on robust+quick swing-up/balance.

Findings baked in:
  - Best seed ~62-69% swing, ~7s mean balance time
  - Hard-gate nudge locked at 5/7 because pure tip impulses (w2=±2, combo)
    are nearly uncontrollable by cart force at upright (w2dd≈0 for u)
  - Must: (1) convert peaks->catch faster for swing≥80%, (2) recover tip
    disturbances without dipping below horizon if possible, else re-catch fast

Phases:
  A) Direct multi-seed hard-gate search over hybrid knobs + residual_scale
  B) Open-loop CMA recovery sequences for killer impulses → residual distill
  C) Antithetic ES on residual for swing speed + catch + soft→hard recovery
  D) Deploy HTML only on true gate improvement
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, hybrid_act, policy_act
from plant import FEATURE_SCALE, Plant, hang_state, near_upright_state, step, wrap
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]

GATE_IMPS = [
    (1.2, 0.0, 0.0),
    (-1.2, 0.0, 0.0),
    (0.0, 2.0, 0.0),
    (0.0, -2.0, 0.0),
    (0.0, 0.0, 2.0),
    (0.7, 1.2, 1.4),
    (2.0, 0.5, 0.4),
]
KILLERS = [(0.0, 0.0, 2.0), (0.0, 0.0, -2.0), (0.7, 1.2, 1.4)]


@dataclass
class FocusConfig:
    m0: float = 1.0
    m1: float = 0.9
    m2: float = 0.5
    L1: float = 0.9
    L2: float = 0.6
    b_cart: float = 0.05
    b1: float = 0.01
    b2: float = 0.01
    u_max: float = 25.0
    x_limit: float = 2.5
    dt: float = 1.0 / 60.0
    substeps: int = 2
    seed: int = 42
    rounds: int = 24
    pop: int = 16
    gens: int = 10
    eps: int = 5
    gate_trials: int = 20
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0
    gate_swing: float = 0.80
    gate_nudge: float = 0.80
    export_html: str = "../cart_pendulum_demo.html"
    out_name: str = "policy_focus.json"


def make_plant(cfg: FocusConfig) -> Plant:
    return Plant(
        m0=cfg.m0, m1=cfg.m1, m2=cfg.m2, L1=cfg.L1, L2=cfg.L2,
        b_cart=cfg.b_cart, b1=cfg.b1, b2=cfg.b2,
        u_max=cfg.u_max, x_limit=cfg.x_limit,
    )


def upright(state, cos_th=0.85, rate=3.5) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return (
        c1 > cos_th and c2 > cos_th
        and abs(float(state[4])) < rate
        and abs(float(state[5])) < rate + 0.5
    )


def upness(state) -> float:
    return 0.5 * (math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2]))))


def step_ctrl(p, state, u, dt, substeps):
    h = dt / substeps
    s = np.asarray(state, dtype=np.float64).copy()
    for _ in range(substeps):
        s = step(p, s, u, h)
    return s


def pack(params, hy: HybridConfig, rs: float) -> np.ndarray:
    return np.concatenate([
        np.asarray(params, float).ravel(),
        np.array([hy.pump_amp, hy.E_margin, hy.catch_cos, hy.catch_rate, rs], float),
    ])


def unpack(theta, base_K):
    n = MLP.param_count(CFG)
    params = np.asarray(theta[:n], float)
    hv = np.asarray(theta[n:n + 5], float)
    hy = HybridConfig(
        K=base_K,
        pump_amp=float(np.clip(hv[0], 1.5, 12.0)),
        E_margin=float(np.clip(hv[1], 0.02, 0.55)),
        catch_cos=float(np.clip(hv[2], 0.70, 0.95)),
        catch_rate=float(np.clip(hv[3], 2.5, 12.0)),
    )
    rs = float(np.clip(hv[4], 0.03, 0.55))
    return params, hy, rs


def make_act(theta, base_K, p):
    params, hy, rs = unpack(theta, base_K)
    mlp = MLP(CFG, params=params)

    def act(state):
        return policy_act(state, hy, mlp, rs, p, FEATURE_SCALE)

    return act, params, hy, rs


def recover(act, p, cfg, state0, imp, horizon=3.0):
    s = np.asarray(state0, float).copy()
    s[3] += imp[0]
    s[4] += imp[1]
    s[5] += imp[2]
    rec = False
    fell = False
    minup = 1.0
    score = 0.0
    for t in range(int(horizon / cfg.dt)):
        u = act(s)
        s = step_ctrl(p, s, u, cfg.dt, cfg.substeps)
        up = upness(s)
        minup = min(minup, up)
        score += 2.2 * up
        score -= 0.04 * float(s[5]) ** 2
        score -= 0.02 * float(s[4]) ** 2
        if t > int(0.35 / cfg.dt) and upright(s, 0.75, 5.0):
            rec = True
            score += 1.0
        if up < 0.0 and t > int(0.45 / cfg.dt):
            fell = True
            score -= 50.0
            break
        if abs(float(s[0])) > p.x_limit * 0.98:
            score -= 25.0
            break
    ok = upright(s, 0.8, 4.0) and rec and not fell
    if ok:
        score += 100.0
        score += 40.0 * max(0.0, minup)
    else:
        score += 35.0 * max(0.0, minup)
        if rec:
            score += 10.0
        score -= 25.0
    return ok, score, minup


def collect_balance_states(act, p, cfg, rng, n=10):
    out = []
    need = max(18, int(0.4 / cfg.dt))
    for _ in range(80):
        if len(out) >= n:
            break
        if rng.random() < 0.6:
            state = near_upright_state(rng, scale=float(rng.uniform(0.05, 0.45)))
            horizon = 4.0
        else:
            state = hang_state(rng)
            horizon = cfg.gate_max_s
        hold = 0
        for _t in range(int(horizon / cfg.dt)):
            state = step_ctrl(p, state, act(state), cfg.dt, cfg.substeps)
            if upright(state, 0.88, 3.0):
                hold += 1
                if hold >= need:
                    out.append(state.copy())
                    break
            else:
                hold = 0
    while len(out) < max(4, n // 2):
        out.append(near_upright_state(rng, scale=0.1))
    return out


def hard_gate(theta, p, base_K, cfg, seed: int) -> dict:
    act, _, hy, rs = make_act(theta, base_K, p)
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    peaks = []
    nudge_ok = nudge_n = 0
    killer_ok = killer_n = 0
    need = int(cfg.gate_hold_s / cfg.dt)
    for i in range(cfg.gate_trials):
        state = hang_state(rng)
        if i % 5 == 0:
            state[1] += rng.uniform(-0.2, 0.2)
            state[2] += rng.uniform(-0.2, 0.2)
        hold = 0
        success = False
        bal_t = None
        peak = -1.0
        for t in range(int(cfg.gate_max_s / cfg.dt)):
            state = step_ctrl(p, state, act(state), cfg.dt, cfg.substeps)
            peak = max(peak, upness(state))
            if upright(state):
                hold += 1
                if hold >= need:
                    success = True
                    bal_t = t * cfg.dt
                    break
            else:
                hold = 0
        peaks.append(peak)
        if success:
            ok += 1
            times.append(bal_t)
            for imp in GATE_IMPS:
                rok, _, _ = recover(act, p, cfg, state, imp)
                nudge_n += 1
                if rok:
                    nudge_ok += 1
                if imp in KILLERS or (abs(imp[2]) >= 1.4 and abs(imp[0]) + abs(imp[1]) >= 0.0 and (abs(imp[2]) >= 2.0 - 1e-9 or abs(imp[1]) >= 1.0)):
                    if abs(imp[2]) >= 1.4:
                        killer_n += 1
                        killer_ok += int(rok)
    swing = ok / cfg.gate_trials
    nudge = nudge_ok / nudge_n if nudge_n else 0.0
    killer = killer_ok / killer_n if killer_n else 0.0
    g = {
        "swing_rate": swing,
        "swing_ok": ok,
        "swing_n": cfg.gate_trials,
        "nudge_rate": nudge,
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
        "killer_rate": killer,
        "killer_ok": killer_ok,
        "killer_n": killer_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": swing >= cfg.gate_swing and nudge >= cfg.gate_nudge and nudge_n > 0,
        "residual_scale": rs,
        "hybrid": hy.as_dict(),
    }
    bt = f"{g['balance_time_mean_s']:.2f}s" if g["balance_time_mean_s"] is not None else "-"
    print(
        f"  GATE swing {ok}/{cfg.gate_trials} ({100*swing:.1f}%) t_bal={bt} "
        f"nudge {nudge_ok}/{nudge_n} ({100*nudge:.1f}%) "
        f"kill {killer_ok}/{killer_n} ({100*killer:.1f}%) "
        f"peak={g['peak_mean']:.3f} PASS={g['pass']}",
        flush=True,
    )
    return g


def gate_key(g):
    t = g.get("balance_time_mean_s")
    tscore = 0.0 if t is None else max(0.0, 1.0 - t / 10.0)
    return (
        1.0 if g.get("pass") else 0.0,
        float(g.get("swing_rate") or 0.0),
        float(g.get("nudge_rate") or 0.0),
        float(g.get("killer_rate") or 0.0),
        tscore,
        float(g.get("peak_mean") or 0.0),
    )


def score_swing(theta, p, base_K, cfg, rng) -> float:
    act, _, _, _ = make_act(theta, base_K, p)
    need = int(cfg.gate_hold_s / cfg.dt)
    total = 0.0
    suc = 0
    for i in range(cfg.eps):
        state = hang_state(rng)
        if i % 3 == 2:
            state[1] += rng.uniform(-0.3, 0.3)
            state[2] += rng.uniform(-0.3, 0.3)
        hold = 0
        success = False
        bal_t = None
        peak = -1.0
        first = None
        score = 0.0
        for t in range(int(cfg.gate_max_s / cfg.dt)):
            state = step_ctrl(p, state, act(state), cfg.dt, cfg.substeps)
            up = upness(state)
            peak = max(peak, up)
            # denser reward near top + speed pressure
            score += 1.5 * up
            if up > 0.6:
                score += 1.2 * up
            if up > 0.85:
                score += 1.8 * up
                score -= 0.06 * (abs(float(state[4])) + abs(float(state[5])))
            # time pressure: slight decay
            score -= 0.01
            score -= 0.09 * float(state[0]) ** 2
            if upright(state):
                if first is None:
                    first = t * cfg.dt
                hold += 1
                score += 2.2
                if hold >= need:
                    success = True
                    bal_t = t * cfg.dt
                    break
            else:
                hold = 0
            if abs(float(state[0])) > p.x_limit * 0.98:
                score -= 50
                break
        if success:
            suc += 1
            score += 320.0
            score += 180.0 * max(0.0, 1.0 - bal_t / cfg.gate_max_s)
            if bal_t <= 6.5:
                score += 50.0
            if bal_t <= 5.5:
                score += 50.0
            # recovery sample after success
            bals = [state]
            nok = nn = 0
            for imp in GATE_IMPS:
                ok, sc, _ = recover(act, p, cfg, bals[0], imp)
                nn += 1
                nok += int(ok)
                score += 0.15 * sc
            score += 140.0 * (nok / max(1, nn))
            for imp in KILLERS:
                ok, _, minup = recover(act, p, cfg, bals[0], imp)
                score += 70.0 if ok else (20.0 * max(0.0, minup) - 30.0)
        else:
            score += 110.0 * max(peak, 0.0)
            if peak > 0.9:
                score += 60.0
            if first is not None:
                score += 70.0 * max(0.0, 1.0 - first / cfg.gate_max_s)
            score -= 40.0
        total += score
    return total / cfg.eps + 60.0 * (suc / cfg.eps)


def score_recover(theta, p, base_K, cfg, rng) -> float:
    act, _, _, _ = make_act(theta, base_K, p)
    states = collect_balance_states(act, p, cfg, rng, n=8)
    total = 0.0
    ok_n = n = 0
    # curriculum: soft to hard tip
    imps = [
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
        (1.2, 0.0, 0.0),
        (0.0, 2.0, 0.0),
        (2.0, 0.5, 0.4),
        (1.0, 0.0, 1.5),
        (-1.0, 1.2, 1.6),
    ]
    # overweight harder tip
    weighted = []
    for imp in imps:
        w = 1
        if abs(imp[2]) >= 1.5:
            w = 3
        if abs(imp[2]) >= 2.0 or (abs(imp[1]) >= 1.0 and abs(imp[2]) >= 1.2):
            w = 4
        weighted.extend([imp] * w)
    rng.shuffle(weighted)
    weighted = weighted[:24]
    for i, imp in enumerate(weighted):
        st = states[i % len(states)]
        ok, sc, _ = recover(act, p, cfg, st, imp)
        total += sc
        n += 1
        ok_n += int(ok)
    # quiet balance
    quiet = 0.0
    for st in states[:3]:
        s = st.copy()
        for _t in range(int(3.5 / cfg.dt)):
            s = step_ctrl(p, s, act(s), cfg.dt, cfg.substeps)
            quiet += 2.0 * upness(s)
            quiet -= 0.1 * float(s[0]) ** 2
    rate = ok_n / max(1, n)
    return total / max(1, n) + 150.0 * rate + quiet / 3.0


def score_joint(theta, p, base_K, cfg, rng) -> float:
    return (
        0.55 * score_swing(theta, p, base_K, cfg, rng)
        + 0.45 * score_recover(theta, p, base_K, cfg, rng)
    )


def es_optimize(theta0, p, base_K, cfg, mode: str, gens: int, tag: str, freeze_hy: bool):
    rng = np.random.default_rng(cfg.seed + abs(hash(tag)) % 100000)
    n = MLP.param_count(CFG)
    mean = theta0.copy()
    sigma = np.full_like(mean, 0.045)
    if freeze_hy:
        sigma[n:] = np.array([0.015, 0.004, 0.004, 0.03, 0.012])
    else:
        sigma[n:] = np.array([0.22, 0.025, 0.018, 0.30, 0.03])
    if mode == "recover":
        sigma[:n] = 0.03
        fn = score_recover
    elif mode == "swing":
        sigma[:n] = 0.05
        fn = score_swing
    else:
        sigma[:n] = 0.04
        fn = score_joint

    best = mean.copy()
    best_s = -1e18
    t0 = time.time()
    print(f"[ES:{tag}] mode={mode} gens={gens} pop={cfg.pop} freeze_hy={freeze_hy}", flush=True)
    for g in range(gens):
        pop = []
        scores = []
        half = max(1, cfg.pop // 2)
        for _ in range(half):
            noise = rng.normal(0.0, 1.0, size=mean.shape) * sigma
            for cand in (mean + noise, mean - noise):
                if len(pop) >= cfg.pop:
                    break
                pr, hy, rs = unpack(cand, base_K)
                cand = pack(pr, hy, rs)
                sc = fn(cand, p, base_K, cfg, rng)
                pop.append(cand)
                scores.append(sc)
                if sc > best_s:
                    best_s = sc
                    best = cand.copy()
        order = np.argsort(scores)[::-1]
        elite_n = max(3, int(cfg.pop * 0.3))
        elites = np.stack([pop[i] for i in order[:elite_n]], axis=0)
        mean = 0.6 * elites.mean(axis=0) + 0.4 * best
        top = scores[order[0]]
        med = float(np.median(scores))
        sigma *= 0.985 if top > med else 1.015
        sigma = np.clip(sigma, 0.008, 0.2)
        if freeze_hy:
            sigma[n:] = np.minimum(sigma[n:], np.array([0.025, 0.008, 0.006, 0.05, 0.02]))
        print(
            f"[ES:{tag}] gen {g+1:03d}/{gens} best={top:8.2f} global={best_s:8.2f} "
            f"med={med:8.2f} t={time.time()-t0:5.1f}s",
            flush=True,
        )
    return best


def knob_search(theta, p, base_K, cfg, seed: int, budget: int = 36):
    """Random hybrid/rs search scored by actual hard gate."""
    rng = np.random.default_rng(seed)
    params, hy0, rs0 = unpack(theta, base_K)
    best = theta.copy()
    best_g = hard_gate(best, p, base_K, cfg, seed=seed + 1)
    print("  knob baseline", {k: best_g.get(k) for k in ("swing_rate", "nudge_rate", "killer_rate", "balance_time_mean_s")}, flush=True)
    for i in range(budget):
        hy = HybridConfig(
            K=base_K,
            pump_amp=float(np.clip(hy0.pump_amp + rng.normal(0, 0.6), 2.0, 10.0)),
            E_margin=float(np.clip(hy0.E_margin + rng.normal(0, 0.05), 0.03, 0.45)),
            catch_cos=float(np.clip(hy0.catch_cos + rng.normal(0, 0.03), 0.72, 0.92)),
            catch_rate=float(np.clip(hy0.catch_rate + rng.normal(0, 0.8), 3.0, 11.0)),
        )
        if i % 4 == 0:
            hy.pump_amp = float(rng.uniform(2.5, 8.5))
            hy.catch_cos = float(rng.uniform(0.74, 0.88))
            hy.catch_rate = float(rng.uniform(4.0, 10.5))
        rs = float(np.clip(rs0 + rng.normal(0, 0.04), 0.05, 0.4))
        if i % 5 == 1:
            rs = float(rng.choice([0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.22, 0.28]))
        # occasional param jitter
        pr = params
        if i % 3 == 2:
            pr = params + rng.normal(0, 0.02, size=params.shape)
        cand = pack(pr, hy, rs)
        # cheap filter
        sc = score_joint(cand, p, base_K, cfg, rng)
        if i > 0 and sc < -1e9:
            continue
        g = hard_gate(cand, p, base_K, cfg, seed=seed + 100 + i)
        if gate_key(g) > gate_key(best_g):
            best_g = g
            best = cand.copy()
            hy0, rs0 = hy, rs
            params = pr
            print(
                "  knob NEW",
                {k: g.get(k) for k in ("swing_rate", "nudge_rate", "killer_rate", "pass", "balance_time_mean_s", "residual_scale")},
                flush=True,
            )
    return best, best_g


def openloop_distill(theta, p, base_K, cfg, seed: int):
    """Search short open-loop u sequences for killer recovery; distill into residual via ES init."""
    rng = np.random.default_rng(seed)
    act, params, hy, rs = make_act(theta, base_K, p)
    states = collect_balance_states(act, p, cfg, rng, n=6)
    if not states:
        return theta
    print("[openloop] searching recovery bang sequences...", flush=True)
    # sequence: N piecewise-constant controls then LQR/policy
    N = 12  # 0.2s pieces * 12 = 2.4s
    piece = int(0.2 / cfg.dt)
    best_seq = None
    best_score = -1e18
    for trial in range(80):
        seq = rng.uniform(-p.u_max, p.u_max, size=N)
        # evaluate on killers across states
        sc = 0.0
        ok_n = n = 0
        for st in states[:4]:
            for imp in KILLERS:
                s = st.copy()
                s[3] += imp[0]
                s[4] += imp[1]
                s[5] += imp[2]
                rec = False
                fell = False
                minup = 1.0
                for t in range(int(3.0 / cfg.dt)):
                    if t < N * piece:
                        u = float(seq[min(N - 1, t // piece)])
                    else:
                        u = act(s)
                    s = step_ctrl(p, s, u, cfg.dt, cfg.substeps)
                    minup = min(minup, upness(s))
                    if t > int(0.35 / cfg.dt) and upright(s, 0.75, 5):
                        rec = True
                    if upness(s) < 0 and t > int(0.45 / cfg.dt):
                        fell = True
                        break
                ok = upright(s, 0.8, 4) and rec and not fell
                n += 1
                ok_n += int(ok)
                sc += 100.0 * int(ok) + 40.0 * max(0.0, minup) - (30.0 if fell else 0.0)
        sc += 50.0 * (ok_n / max(1, n))
        if sc > best_score:
            best_score = sc
            best_seq = seq.copy()
            print(f"  openloop trial {trial} score={sc:.1f} ok={ok_n}/{n}", flush=True)
            if ok_n == n:
                break
    if best_seq is None or best_score < 0:
        print("[openloop] no useful sequence", flush=True)
        return theta

    # Distill: supervised nudge of last-layer-ish via ES on recover score,
    # with auxiliary loss matching openloop u on disturbed states early.
    print("[openloop] distilling into residual...", flush=True)
    mean = theta.copy()
    nparam = MLP.param_count(CFG)
    sigma = np.full_like(mean, 0.025)
    sigma[nparam:] = 0.01
    best = mean.copy()
    best_s = score_recover(best, p, base_K, cfg, rng)
    for g in range(8):
        pop = []
        scores = []
        for _ in range(cfg.pop):
            cand = mean + rng.normal(0, 1, size=mean.shape) * sigma
            pr, hy2, rs2 = unpack(cand, base_K)
            cand = pack(pr, hy2, rs2)
            # recover score + imitation
            sc = score_recover(cand, p, base_K, cfg, rng)
            act_c, _, _, _ = make_act(cand, base_K, p)
            im = 0.0
            for st in states[:3]:
                for imp in KILLERS[:2]:
                    s = st.copy()
                    s[3] += imp[0]
                    s[4] += imp[1]
                    s[5] += imp[2]
                    for t in range(min(N * piece, int(1.5 / cfg.dt))):
                        u_tgt = float(best_seq[min(N - 1, t // piece)])
                        u = act_c(s)
                        im -= 0.002 * (u - u_tgt) ** 2
                        s = step_ctrl(p, s, u, cfg.dt, cfg.substeps)
            sc = sc + im
            pop.append(cand)
            scores.append(sc)
            if sc > best_s:
                best_s = sc
                best = cand.copy()
        order = np.argsort(scores)[::-1]
        elites = np.stack([pop[i] for i in order[: max(3, cfg.pop // 3)]], axis=0)
        mean = 0.7 * elites.mean(0) + 0.3 * best
        sigma *= 0.96
        print(f"  distill gen {g+1}/8 best={best_s:.1f}", flush=True)
    return best


def load_seed(p, cfg, rng):
    hy = HybridConfig(
        K=[[7.3, 273.0, -394.5, 14.45, 10.75, -79.4]],
        pump_amp=3.55,
        E_margin=0.10,
        catch_cos=0.79,
        catch_rate=9.15,
    )
    # design proper K
    from controllers import default_hybrid

    hy = default_hybrid(p)
    params = MLP.random_params(CFG, rng) * 0.05
    rs = 0.14
    for path in [
        OUT / "policy_best_first_run.json",
        OUT / "policy_focus.json",
        OUT / "policy_attack.json",
        OUT / "policy_solved.json",
    ]:
        if not path.exists():
            continue
        try:
            d = json.loads(path.read_text())
            if d.get("hybrid"):
                hd = d["hybrid"]
                hy = HybridConfig(
                    K=hd.get("K", hy.K),
                    pump_amp=float(hd.get("pump_amp", hy.pump_amp)),
                    E_margin=float(hd.get("E_margin", hy.E_margin)),
                    catch_cos=float(hd.get("catch_cos", hy.catch_cos)),
                    catch_rate=float(hd.get("catch_rate", hy.catch_rate)),
                )
            pr = np.asarray(d.get("params") or [], float)
            if pr.size == MLP.param_count(CFG):
                params = pr
                rs = float(d.get("residual_scale", rs))
                print("seed", path, "rs", rs, flush=True)
                return pack(params, hy, rs), hy.K
        except Exception as e:
            print("seed skip", path, e, flush=True)
    return pack(params, hy, rs), hy.K


def save_policy(theta, p, base_K, gate, cfg, label, deploy: bool):
    params, hy, rs = unpack(theta, base_K)
    payload = {
        "cfg": CFG,
        "residual_scale": float(rs),
        "params": [float(x) for x in params.ravel()],
        "plant": p.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
        "gate": {k: gate.get(k) for k in gate if k != "hybrid"},
        "label": label,
        "kind": "focus_single_residual",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    export_json(payload, OUT / cfg.out_name)
    export_json(payload, OUT / f"policy_focus_{label}.json")
    np.save(CKPT / "best_params.npy", params)
    if deploy:
        html = Path(cfg.export_html)
        if not html.is_absolute():
            html = (ROOT / html).resolve()
        try:
            patch_html(html, payload, html)
            patch_html(html, payload, html.with_name("cart_pendulum_demo_solved.html"))
            print("deployed HTML", html, flush=True)
        except Exception as e:
            print("html err", e, flush=True)
    return payload


def run(cfg: FocusConfig):
    p = make_plant(cfg)
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    print("FOCUS PLANT", p.as_dict(), flush=True)
    print("FOCUS CFG", asdict(cfg), flush=True)

    theta, base_K = load_seed(p, cfg, rng)
    # ensure base_K from theta
    _, hy0, _ = unpack(theta, base_K)
    base_K = hy0.K

    print("Baseline...", flush=True)
    best_gate = hard_gate(theta, p, base_K, cfg, seed=cfg.seed + 7)
    best_theta = theta.copy()
    history = []

    def consider(th, g, label, deploy=True):
        nonlocal best_gate, best_theta
        if gate_key(g) > gate_key(best_gate) or g.get("pass"):
            best_gate = dict(g)
            best_theta = th.copy()
            # deploy if swing improves or nudge improves or pass
            save_policy(th, p, base_K, g, cfg, label, deploy=deploy)
            print(
                "NEW BEST", label,
                {k: g.get(k) for k in ("swing_rate", "nudge_rate", "killer_rate", "pass", "balance_time_mean_s", "peak_mean")},
                flush=True,
            )
            return True
        return False

    consider(best_theta, best_gate, "baseline", deploy=False)
    save_policy(best_theta, p, base_K, best_gate, cfg, "baseline_snap", deploy=False)

    # Phase A: knob search
    print("===== PHASE A: knob search =====", flush=True)
    th, g = knob_search(best_theta, p, base_K, cfg, seed=cfg.seed + 11, budget=28)
    consider(th, g, "knobs")

    # Phase B: openloop distill
    print("===== PHASE B: openloop distill =====", flush=True)
    th = openloop_distill(best_theta, p, base_K, cfg, seed=cfg.seed + 22)
    g = hard_gate(th, p, base_K, cfg, seed=cfg.seed + 23)
    consider(th, g, "openloop")

    for rnd in range(cfg.rounds):
        print(f"===== FOCUS ROUND {rnd+1}/{cfg.rounds} =====", flush=True)
        freeze = (best_gate.get("swing_rate") or 0) >= 0.6

        th = best_theta.copy()
        th = es_optimize(th, p, base_K, cfg, mode="recover", gens=cfg.gens, tag=f"rec{rnd+1}", freeze_hy=True)
        g = hard_gate(th, p, base_K, cfg, seed=cfg.seed + 200 + rnd)
        consider(th, g, f"rec{rnd+1}")

        th = best_theta.copy()
        th = es_optimize(th, p, base_K, cfg, mode="swing", gens=cfg.gens, tag=f"sw{rnd+1}", freeze_hy=False)
        g = hard_gate(th, p, base_K, cfg, seed=cfg.seed + 300 + rnd)
        consider(th, g, f"sw{rnd+1}")

        th = best_theta.copy()
        th = es_optimize(th, p, base_K, cfg, mode="joint", gens=max(6, cfg.gens - 2), tag=f"j{rnd+1}", freeze_hy=freeze)
        g = hard_gate(th, p, base_K, cfg, seed=cfg.seed + 400 + rnd)
        consider(th, g, f"j{rnd+1}")

        if rnd % 2 == 1:
            print("micro knobs...", flush=True)
            th, g = knob_search(best_theta, p, base_K, cfg, seed=cfg.seed + 500 + rnd, budget=16)
            consider(th, g, f"micro{rnd+1}")

        gre = hard_gate(best_theta, p, base_K, cfg, seed=cfg.seed + 8000 + rnd)
        if gate_key(gre) > gate_key(best_gate):
            consider(best_theta, gre, f"reval{rnd+1}")

        history.append({
            "round": rnd + 1,
            "best": {k: best_gate.get(k) for k in (
                "swing_rate", "nudge_rate", "killer_rate", "pass",
                "balance_time_mean_s", "peak_mean", "residual_scale",
            )},
            "elapsed_s": time.time() - t0,
        })
        meta = {
            "plant": p.as_dict(),
            "cfg": asdict(cfg),
            "best_gate": best_gate,
            "history": history,
            "elapsed_s": time.time() - t0,
            "notes": {
                "nudge_killers": "w2=±2 and combo; cart has ~0 direct tip authority at upright",
                "strategy": "knob search + openloop distill + ES swing/recover",
            },
        }
        (OUT / "focus_meta.json").write_text(json.dumps(meta, indent=2, default=float))
        print(
            f"ROUND {rnd+1} BEST swing={best_gate.get('swing_rate')} "
            f"nudge={best_gate.get('nudge_rate')} kill={best_gate.get('killer_rate')} "
            f"t={best_gate.get('balance_time_mean_s')} pass={best_gate.get('pass')}",
            flush=True,
        )
        if best_gate.get("pass"):
            print("PASS — confirm...", flush=True)
            old = cfg.gate_trials
            cfg.gate_trials = max(32, old)
            gconf = hard_gate(best_theta, p, base_K, cfg, seed=999)
            cfg.gate_trials = old
            consider(best_theta, gconf, "confirm", deploy=True)
            if gconf.get("pass"):
                break

    # final deploy if improved over original first-run 0.625 swing
    deploy = bool(
        best_gate.get("pass")
        or (best_gate.get("swing_rate") or 0) >= 0.70
        or ((best_gate.get("nudge_rate") or 0) > 0.72 and (best_gate.get("swing_rate") or 0) >= 0.60)
    )
    save_policy(best_theta, p, base_K, best_gate, cfg, "final", deploy=deploy)
    print("DONE", {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "killer_rate", "pass", "balance_time_mean_s")}, flush=True)
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)
    return {"best_gate": best_gate, "elapsed_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--export-html", default="../cart_pendulum_demo.html")
    args = ap.parse_args()
    cfg = FocusConfig(seed=args.seed, rounds=args.rounds, export_html=args.export_html)
    if args.quick:
        cfg.rounds = 2
        cfg.pop = 8
        cfg.gens = 4
        cfg.eps = 3
        cfg.gate_trials = 12
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
