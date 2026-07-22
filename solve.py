#!/usr/bin/env python3
"""Parametric end-to-end cart-double-pendulum solver.

One entry point for any plant (masses/lengths/friction):
  1) Design LQR catch gains for the plant
  2) Tune hybrid energy-pump / catch knobs on the real plant
  3) Collect transitions + fit sparse GP residual dynamics
  4) Train residual MLP on plant (+ optional GP rollouts)
  5) Hard-gate: hang -> upright hold >=2s within 10s, then nudges

Example:
  python3 solve.py --m1 0.9 --L1 0.9 --m2 0.5 --L2 0.6 --rounds 12
  python3 solve.py --quick
  python3 solve.py --config out/my_plant.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, default_hybrid, hybrid_act, policy_act
from gp_model import GPConfig, MultiOutputGP, delta_state, state_control_features, transitions_from_rollout
from plant import FEATURE_SCALE, Plant, hang_state, near_upright_state, plant_from_dict, step, wrap
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
CFG = [6, 48, 48, 24, 1]


@dataclass
class SolveConfig:
    # plant
    m0: float = 1.0
    m1: float = 0.9
    m2: float = 0.5
    L1: float = 0.9
    L2: float = 0.6
    b_cart: float = 0.05
    b1: float = 0.01
    b2: float = 0.01
    mu_cart: float = 0.0
    mu1: float = 0.0
    mu2: float = 0.0
    u_max: float = 25.0
    x_limit: float = 2.5
    # control / train
    dt: float = 1.0 / 60.0
    substeps: int = 2
    seed: int = 7
    residual_scale: float = 0.28
    # hybrid tune
    hybrid_trials: int = 10
    hybrid_search: int = 48
    # GP
    collect_episodes: int = 24
    collect_seconds: float = 3.0
    gp_max_points: int = 700
    # residual GA
    pop: int = 16
    gens_balance: int = 10
    gens_swing: int = 14
    eps_balance: int = 5
    eps_swing: int = 4
    rounds: int = 12
    # gate
    gate_trials: int = 16
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0
    gate_swing: float = 0.80
    gate_nudge: float = 0.80
    export_html: str = "../cart_pendulum_demo.html"
    out_name: str = "policy_solved.json"


def make_plant(cfg: SolveConfig) -> Plant:
    return Plant(
        m0=cfg.m0,
        m1=cfg.m1,
        m2=cfg.m2,
        L1=cfg.L1,
        L2=cfg.L2,
        b_cart=cfg.b_cart,
        b1=cfg.b1,
        b2=cfg.b2,
        mu_cart=cfg.mu_cart,
        mu1=cfg.mu1,
        mu2=cfg.mu2,
        u_max=cfg.u_max,
        x_limit=cfg.x_limit,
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


def upness(state) -> float:
    return 0.5 * (
        math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2])))
    )


def step_ctrl(p: Plant, state, u, dt, substeps):
    h = dt / substeps
    s = state
    for _ in range(substeps):
        s = step(p, s, u, h)
    return s


def pack_theta(params: np.ndarray, hy: HybridConfig, residual_scale: float) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(params, dtype=np.float64).ravel(),
            np.array(
                [hy.pump_amp, hy.E_margin, hy.catch_cos, hy.catch_rate, residual_scale],
                dtype=np.float64,
            ),
        ]
    )


def unpack_theta(theta: np.ndarray, base_K) -> tuple[np.ndarray, HybridConfig, float]:
    n = MLP.param_count(CFG)
    params = np.asarray(theta[:n], dtype=np.float64)
    hv = np.asarray(theta[n : n + 5], dtype=np.float64)
    hy = HybridConfig(
        K=base_K,
        pump_amp=float(np.clip(hv[0], 1.2, 10.0)),
        E_margin=float(np.clip(hv[1], 0.01, 0.55)),
        catch_cos=float(np.clip(hv[2], 0.70, 0.95)),
        catch_rate=float(np.clip(hv[3], 2.0, 10.0)),
    )
    residual_scale = float(np.clip(hv[4], 0.05, 0.7))
    return params, hy, residual_scale


def eval_hybrid_only(p: Plant, hy: HybridConfig, cfg: SolveConfig, trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ok = 0
    peaks = []
    times = []
    need = int(cfg.gate_hold_s / cfg.dt)
    for _ in range(trials):
        state = hang_state(rng)
        hold = 0
        peak = -1.0
        bal_t = None
        success = False
        for t in range(int(cfg.gate_max_s / cfg.dt)):
            u = hybrid_act(state, hy, p)
            state = step_ctrl(p, state, u, cfg.dt, cfg.substeps)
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
    return {
        "swing_rate": ok / trials,
        "peak_mean": float(np.mean(peaks)),
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "ok": ok,
        "n": trials,
    }


def tune_hybrid(p: Plant, cfg: SolveConfig) -> HybridConfig:
    base = default_hybrid(p)
    rng = np.random.default_rng(cfg.seed + 11)
    best_hy = base
    best = eval_hybrid_only(p, base, cfg, trials=max(8, cfg.hybrid_trials), seed=cfg.seed)
    print(
        f"[hybrid] baseline swing={best['swing_rate']:.2f} peak={best['peak_mean']:.3f}",
        flush=True,
    )
    # seed candidates around stronger pumps / earlier catch
    seeds = [
        (3.5, 0.12, 0.82, 5.0),
        (5.0, 0.15, 0.80, 6.0),
        (6.5, 0.18, 0.78, 6.5),
        (7.5, 0.22, 0.76, 7.0),
        (4.0, 0.08, 0.85, 4.5),
        (8.0, 0.25, 0.74, 7.5),
    ]
    cands = [base]
    for pump, em, cc, cr in seeds:
        cands.append(
            HybridConfig(K=base.K, pump_amp=pump, E_margin=em, catch_cos=cc, catch_rate=cr)
        )
    for _ in range(cfg.hybrid_search):
        cands.append(
            HybridConfig(
                K=base.K,
                pump_amp=float(rng.uniform(2.0, 9.5)),
                E_margin=float(rng.uniform(0.03, 0.40)),
                catch_cos=float(rng.uniform(0.72, 0.92)),
                catch_rate=float(rng.uniform(2.8, 9.0)),
            )
        )
    for i, hy in enumerate(cands):
        ev = eval_hybrid_only(p, hy, cfg, trials=cfg.hybrid_trials, seed=cfg.seed + 100 + i)
        score = ev["swing_rate"] * 100.0 + 0.15 * max(ev["peak_mean"], 0.0)
        if ev["balance_time_mean_s"] is not None:
            score += 0.5 * max(0.0, 1.0 - ev["balance_time_mean_s"] / cfg.gate_max_s)
        best_score = best["swing_rate"] * 100.0 + 0.15 * max(best["peak_mean"], 0.0)
        if score > best_score:
            best = ev
            best_hy = hy
            print(
                f"[hybrid] cand {i:03d} swing={ev['swing_rate']:.2f} peak={ev['peak_mean']:.3f} "
                f"pump={hy.pump_amp:.2f} Em={hy.E_margin:.3f} cc={hy.catch_cos:.3f} cr={hy.catch_rate:.2f}",
                flush=True,
            )
    print(f"[hybrid] selected {best_hy.as_dict()} gate={best}", flush=True)
    return best_hy


def collect_transitions(p: Plant, hy: HybridConfig, params, residual_scale, cfg: SolveConfig, seed: int):
    rng = np.random.default_rng(seed)
    mlp = MLP(CFG, params=params) if params is not None else None
    xs, ys = [], []
    for ep in range(cfg.collect_episodes):
        if ep % 3 == 0:
            state = hang_state(rng)
        elif ep % 3 == 1:
            state = near_upright_state(rng, scale=float(rng.uniform(0.3, 1.0)))
        else:
            state = hang_state(rng)
            state[1] += rng.uniform(-0.4, 0.4)
            state[2] += rng.uniform(-0.4, 0.4)
        steps = int(cfg.collect_seconds / cfg.dt)
        for t in range(steps):
            if mlp is None or rng.random() < 0.35:
                # exploratory hybrid / random bang
                if rng.random() < 0.2:
                    u = float(rng.uniform(-p.u_max, p.u_max) * 0.7)
                else:
                    u = hybrid_act(state, hy, p)
            else:
                u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
            s0 = state.copy()
            state = step_ctrl(p, state, u, cfg.dt, cfg.substeps)
            xs.append(state_control_features(s0, u, p))
            ys.append(delta_state(s0, state))
    X = np.asarray(xs, dtype=np.float64)
    Y = np.asarray(ys, dtype=np.float64)
    return X, Y


def fit_gp(X, Y, cfg: SolveConfig, seed: int) -> MultiOutputGP:
    gp = MultiOutputGP(
        GPConfig(
            lengthscale=0.7,
            signal_var=0.35,
            noise_var=1.5e-3,
            max_points=cfg.gp_max_points,
            seed=seed,
        )
    )
    info = gp.fit(X, Y)
    print(f"[gp] fitted n={info['n_points']}", flush=True)
    return gp


def rollout_on(model, p: Plant, state, u, cfg: SolveConfig, use_gp: bool):
    if use_gp and isinstance(model, MultiOutputGP) and model.fitted:
        # one control-dt GP step
        return model.step(state, u, p)
    return step_ctrl(p, state, u, cfg.dt, cfg.substeps)


def balance_score(theta, p, base_K, cfg, rng, use_gp, gp):
    params, hy, residual_scale = unpack_theta(theta, base_K)
    mlp = MLP(CFG, params=params)
    total = 0.0
    held = 0
    need = int(cfg.gate_hold_s / cfg.dt)
    for _ in range(cfg.eps_balance):
        state = near_upright_state(rng, scale=float(rng.uniform(0.2, 1.0)))
        score = 0.0
        hold = 0
        held2 = False
        for _t in range(int(6.0 / cfg.dt)):
            u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
            state = rollout_on(gp, p, state, u, cfg, use_gp)
            up = upness(state)
            score += 2.0 * up
            score -= 0.12 * float(state[0]) ** 2
            score -= 0.015 * (float(state[3]) ** 2 + float(state[4]) ** 2 + float(state[5]) ** 2)
            if upright(state, 0.82, 4.0):
                hold += 1
                score += 1.0
                if hold >= need:
                    held2 = True
            else:
                hold = 0
            if abs(float(state[0])) > p.x_limit * 0.98:
                score -= 25
                break
        if held2:
            held += 1
            score += 100.0
            # light nudge probes
            nok = nn = 0
            for imp in [(1.1, 0, 0), (-1.1, 0, 0), (0, 1.8, 0), (0, 0, 1.8)]:
                s2 = state.copy()
                s2[3] += imp[0]
                s2[4] += imp[1]
                s2[5] += imp[2]
                rec = False
                fell = False
                for t in range(int(2.5 / cfg.dt)):
                    u = policy_act(s2, hy, mlp, residual_scale, p, FEATURE_SCALE)
                    s2 = rollout_on(gp, p, s2, u, cfg, use_gp)
                    if t > int(0.3 / cfg.dt) and upright(s2, 0.75, 5.0):
                        rec = True
                    if upness(s2) < 0 and t > int(0.4 / cfg.dt):
                        fell = True
                        break
                nn += 1
                if upright(s2, 0.8, 4.0) and rec and not fell:
                    nok += 1
            score += 70.0 * (nok / max(1, nn))
        else:
            score -= 20.0
        total += score
    return total / cfg.eps_balance + 20.0 * (held / max(1, cfg.eps_balance))


def swing_score(theta, p, base_K, cfg, rng, use_gp, gp, with_nudges=True):
    params, hy, residual_scale = unpack_theta(theta, base_K)
    mlp = MLP(CFG, params=params)
    total = 0.0
    suc = 0
    need = int(cfg.gate_hold_s / cfg.dt)
    for _ in range(cfg.eps_swing):
        state = hang_state(rng)
        hold = 0
        success = False
        bal_t = None
        first = None
        peak = -1.0
        for t in range(int(cfg.gate_max_s / cfg.dt)):
            u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
            state = rollout_on(gp, p, state, u, cfg, use_gp)
            peak = max(peak, upness(state))
            if upright(state):
                if first is None:
                    first = t * cfg.dt
                hold += 1
                if hold >= need:
                    success = True
                    bal_t = t * cfg.dt
                    break
            else:
                hold = 0
        score = 0.0
        if success:
            suc += 1
            score += 320.0
            score += 130.0 * max(0.0, 1.0 - bal_t / cfg.gate_max_s)
            if with_nudges:
                nok = nn = 0
                for imp in [
                    (1.2, 0, 0),
                    (-1.2, 0, 0),
                    (0, 2.0, 0),
                    (0, -2.0, 0),
                    (0, 0, 2.0),
                    (0.8, 1.2, 1.2),
                ]:
                    s2 = state.copy()
                    s2[3] += imp[0]
                    s2[4] += imp[1]
                    s2[5] += imp[2]
                    rec = False
                    fell = False
                    for t in range(int(3.0 / cfg.dt)):
                        u = policy_act(s2, hy, mlp, residual_scale, p, FEATURE_SCALE)
                        s2 = rollout_on(gp, p, s2, u, cfg, use_gp)
                        if t > int(0.35 / cfg.dt) and upright(s2, 0.75, 5.0):
                            rec = True
                        if upness(s2) < 0 and t > int(0.45 / cfg.dt):
                            fell = True
                            break
                    nn += 1
                    if upright(s2, 0.8, 4.0) and rec and not fell:
                        nok += 1
                score += 110.0 * (nok / max(1, nn))
        else:
            score += 70.0 * max(peak, 0.0)
            if first is not None:
                score += 45.0 * max(0.0, 1.0 - first / cfg.gate_max_s)
                score += 25.0
            score += 0.08 * hold
            score -= 55.0
        score -= 2.0 * abs(float(state[0]))
        total += score
    return total / cfg.eps_swing + 25.0 * (suc / max(1, cfg.eps_swing))


def ga_optimize(theta0, p, base_K, cfg, tag, mode, gens, use_gp, gp):
    rng = np.random.default_rng(cfg.seed + abs(hash(tag)) % 100000)
    n = MLP.param_count(CFG)
    mean = theta0.copy()
    sigma = np.full_like(mean, 0.075)
    if mode == "balance":
        sigma[n:] = np.array([0.18, 0.025, 0.02, 0.25, 0.04])
    else:
        sigma[n:] = np.array([0.35, 0.04, 0.03, 0.35, 0.05])
    elite_n = max(2, int(cfg.pop * 0.25))
    best = mean.copy()
    best_s = -1e18
    t0 = time.time()
    print(f"[GA:{tag}] mode={mode} gens={gens} pop={cfg.pop} gp={use_gp}", flush=True)
    for g in range(gens):
        cands = [mean]
        for _ in range(cfg.pop - 1):
            cands.append(mean + rng.normal(0.0, 1.0, size=mean.size) * sigma)
        pop = []
        scores = []
        for cand in cands:
            params, hy, rs = unpack_theta(cand, base_K)
            cand = pack_theta(params, hy, rs)
            if mode == "balance":
                s = balance_score(cand, p, base_K, cfg, rng, use_gp, gp)
            else:
                s = swing_score(cand, p, base_K, cfg, rng, use_gp, gp, with_nudges=True)
            pop.append(cand)
            scores.append(s)
            if s > best_s:
                best_s = s
                best = cand.copy()
        order = np.argsort(scores)[::-1]
        elites = [pop[i] for i in order[:elite_n]]
        mean = 0.65 * np.mean(np.stack(elites, 0), 0) + 0.35 * best
        sigma *= 0.975
        floor = np.concatenate([np.full(n, 0.01), np.array([0.05, 0.006, 0.005, 0.05, 0.01])])
        sigma = np.maximum(sigma, floor)
        print(
            f"[GA:{tag}] gen {g+1:03d}/{gens} best={scores[order[0]]:8.2f} "
            f"global={best_s:8.2f} t={time.time()-t0:5.1f}s",
            flush=True,
        )
    return best, best_s


def hard_gate(theta, p, base_K, cfg: SolveConfig, seed: int) -> dict:
    params, hy, residual_scale = unpack_theta(theta, base_K)
    mlp = MLP(CFG, params=params)
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    peaks = []
    nudge_ok = nudge_n = 0
    need = int(cfg.gate_hold_s / cfg.dt)
    for _ in range(cfg.gate_trials):
        state = hang_state(rng)
        hold = 0
        success = False
        bal_t = None
        peak = -1.0
        for t in range(int(cfg.gate_max_s / cfg.dt)):
            u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
            state = step_ctrl(p, state, u, cfg.dt, cfg.substeps)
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
            for imp in [
                (1.2, 0, 0),
                (-1.2, 0, 0),
                (0, 2.0, 0),
                (0, -2.0, 0),
                (0, 0, 2.0),
                (0.7, 1.2, 1.4),
                (2.0, 0.5, 0.4),
            ]:
                s2 = state.copy()
                s2[3] += imp[0]
                s2[4] += imp[1]
                s2[5] += imp[2]
                rec = False
                fell = False
                for t in range(int(3.0 / cfg.dt)):
                    u = policy_act(s2, hy, mlp, residual_scale, p, FEATURE_SCALE)
                    s2 = step_ctrl(p, s2, u, cfg.dt, cfg.substeps)
                    if t > int(0.4 / cfg.dt) and upright(s2, 0.75, 5.0):
                        rec = True
                    if upness(s2) < 0 and t > int(0.5 / cfg.dt):
                        fell = True
                        break
                nudge_n += 1
                if upright(s2, 0.8, 4.0) and rec and not fell:
                    nudge_ok += 1
    summary = {
        "swing_rate": ok / cfg.gate_trials,
        "swing_ok": ok,
        "swing_n": cfg.gate_trials,
        "nudge_rate": (nudge_ok / nudge_n) if nudge_n else 0.0,
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": (ok / cfg.gate_trials >= cfg.gate_swing)
        and ((nudge_ok / max(1, nudge_n) >= cfg.gate_nudge) if nudge_n else False),
        "hybrid": hy.as_dict(),
        "residual_scale": residual_scale,
        "plant": p.as_dict(),
    }
    bt = (
        f"{summary['balance_time_mean_s']:.2f}s"
        if summary["balance_time_mean_s"] is not None
        else "-"
    )
    print(
        f"  GATE swing {ok}/{cfg.gate_trials} ({100*summary['swing_rate']:.1f}%) "
        f"t_bal={bt} nudge {nudge_ok}/{nudge_n} ({100*summary['nudge_rate']:.1f}%) "
        f"peak={summary['peak_mean']:.3f} PASS={summary['pass']}",
        flush=True,
    )
    return summary


def payload(params, hy, residual_scale, p: Plant):
    return {
        "cfg": CFG,
        "residual_scale": residual_scale,
        "params": [float(x) for x in np.asarray(params).ravel()],
        "plant": p.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
    }


def solve(cfg: SolveConfig) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    p = make_plant(cfg)
    t0 = time.time()
    print("SOLVE PLANT", p.as_dict(), flush=True)
    print("SOLVE CFG", {k: getattr(cfg, k) for k in asdict(cfg)}, flush=True)

    # 1) hybrid tune on true plant
    hy = tune_hybrid(p, cfg)
    base_K = hy.K

    # 2) init residual params
    rng = np.random.default_rng(cfg.seed)
    warm = CKPT / "best_params_solved.npy"
    if not warm.exists():
        warm = CKPT / "best_params_gp_fixed.npy"
    if warm.exists() and np.load(warm).size == MLP.param_count(CFG):
        params = np.load(warm)
        print("warm", warm, flush=True)
    else:
        params = MLP.random_params(CFG, rng) * 0.10

    residual_scale = cfg.residual_scale
    theta = pack_theta(params, hy, residual_scale)

    print("Baseline hard gate...", flush=True)
    base_gate = hard_gate(theta, p, base_K, cfg, seed=cfg.seed + 999)

    # 3) collect + GP
    X, Y = collect_transitions(p, hy, params, residual_scale, cfg, seed=cfg.seed + 3)
    gp = fit_gp(X, Y, cfg, seed=cfg.seed)

    history = []
    best_gate = dict(base_gate)
    best_theta = theta.copy()

    # catch pretrain on plant (not GP) for reliable hold
    print("===== BALANCE PRETRAIN (plant) =====", flush=True)
    theta, _ = ga_optimize(
        theta, p, base_K, cfg, tag="bal-pre", mode="balance", gens=cfg.gens_balance, use_gp=False, gp=gp
    )
    print("Hard gate after balance pretrain...", flush=True)
    g0 = hard_gate(theta, p, base_K, cfg, seed=cfg.seed + 1000)
    if g0["swing_rate"] >= best_gate.get("swing_rate", -1):
        best_gate = g0
        best_theta = theta.copy()
        params, hy, residual_scale = unpack_theta(theta, base_K)
        np.save(CKPT / "best_params_solved.npy", params)
        export_json(payload(params, hy, residual_scale, p), OUT / cfg.out_name)

    for rnd in range(cfg.rounds):
        print(f"===== ROUND {rnd+1}/{cfg.rounds} =====", flush=True)
        # refresh data/GP each round under current policy
        params, hy, residual_scale = unpack_theta(theta, base_K)
        Xn, Yn = collect_transitions(
            p, hy, params, residual_scale, cfg, seed=cfg.seed + 50 + 17 * rnd
        )
        # keep a bounded pool
        X = np.concatenate([X, Xn], axis=0)
        Y = np.concatenate([Y, Yn], axis=0)
        if len(X) > 5000:
            idx = np.random.default_rng(cfg.seed + rnd).choice(len(X), size=5000, replace=False)
            X, Y = X[idx], Y[idx]
        gp = fit_gp(X, Y, cfg, seed=cfg.seed + rnd)

        # alternate plant-true balance polish and GP-accelerated swing search
        if rnd < 3 or (best_gate.get("swing_rate") or 0) < 0.35:
            theta, _ = ga_optimize(
                theta,
                p,
                base_K,
                cfg,
                tag=f"bal-r{rnd+1}",
                mode="balance",
                gens=max(6, cfg.gens_balance // 2),
                use_gp=False,
                gp=gp,
            )
        # swing primarily on true plant for gate alignment; GP used as aux every other round
        use_gp = (rnd % 2 == 1) and gp.fitted
        theta, _ = ga_optimize(
            theta,
            p,
            base_K,
            cfg,
            tag=f"swing-r{rnd+1}",
            mode="swing",
            gens=cfg.gens_swing,
            use_gp=use_gp,
            gp=gp,
        )

        # residual scale local search on true plant
        params, hy, residual_scale = unpack_theta(theta, base_K)
        best_rs, best_rs_s = residual_scale, -1e18
        for rs in sorted(
            set(
                [
                    residual_scale,
                    max(0.08, residual_scale - 0.08),
                    min(0.6, residual_scale + 0.08),
                    0.15,
                    0.22,
                    0.30,
                    0.40,
                ]
            )
        ):
            th = pack_theta(params, hy, rs)
            s = swing_score(
                th, p, base_K, cfg, np.random.default_rng(cfg.seed + 9 + rnd), False, gp, True
            )
            print(f"scale {rs:.2f} -> {s:.2f}", flush=True)
            if s > best_rs_s:
                best_rs_s = s
                best_rs = rs
        residual_scale = best_rs
        theta = pack_theta(params, hy, residual_scale)
        print("selected residual_scale", residual_scale, flush=True)

        print("Hard gate...", flush=True)
        gate = hard_gate(theta, p, base_K, cfg, seed=cfg.seed + 2000 + rnd)
        params, hy, residual_scale = unpack_theta(theta, base_K)
        print(
            f"hybrid pump={hy.pump_amp:.2f} Em={hy.E_margin:.3f} "
            f"cc={hy.catch_cos:.3f} cr={hy.catch_rate:.2f} rs={residual_scale:.2f}",
            flush=True,
        )

        better = gate["swing_rate"] > best_gate.get("swing_rate", -1) + 1e-12 or (
            abs(gate["swing_rate"] - best_gate.get("swing_rate", -1)) < 1e-12
            and gate["nudge_rate"] > best_gate.get("nudge_rate", -1)
        )
        if better or gate["pass"]:
            best_gate = gate
            best_theta = theta.copy()
            np.save(CKPT / "best_params_solved.npy", params)
            np.save(CKPT / "best_params.npy", params)
            pl = payload(params, hy, residual_scale, p)
            export_json(pl, OUT / cfg.out_name)
            export_json(pl, OUT / f"policy_solved_r{rnd+1}.json")
            html = Path(cfg.export_html)
            if not html.is_absolute():
                html = (ROOT / html).resolve()
            try:
                patch_html(html, pl, html.with_name("cart_pendulum_demo_solved.html"))
                if gate["pass"]:
                    patch_html(html, pl, html)
                    patch_html(html, pl, html.with_name("cart_pendulum_demo_new.html"))
                    print("DEPLOYED live demo", html, flush=True)
            except Exception as e:
                print("html err", e, flush=True)
            print("saved best", flush=True)

        history.append(
            {
                "round": rnd + 1,
                "gate": {
                    k: gate[k]
                    for k in (
                        "swing_rate",
                        "nudge_rate",
                        "pass",
                        "swing_ok",
                        "swing_n",
                        "nudge_ok",
                        "nudge_n",
                        "peak_mean",
                        "balance_time_mean_s",
                    )
                },
                "residual_scale": residual_scale,
                "hybrid": hy.as_dict(),
                "elapsed_s": time.time() - t0,
                "n_transitions": int(len(X)),
            }
        )
        meta = {
            "plant": p.as_dict(),
            "cfg": asdict(cfg),
            "history": history,
            "best_gate": {
                k: best_gate.get(k)
                for k in (
                    "swing_rate",
                    "nudge_rate",
                    "pass",
                    "swing_ok",
                    "swing_n",
                    "nudge_ok",
                    "nudge_n",
                    "peak_mean",
                    "balance_time_mean_s",
                )
            },
            "best_hybrid": unpack_theta(best_theta, base_K)[1].as_dict(),
            "best_residual_scale": unpack_theta(best_theta, base_K)[2],
            "baseline_gate": {
                k: base_gate.get(k)
                for k in ("swing_rate", "nudge_rate", "pass", "swing_ok", "swing_n")
            },
        }
        (OUT / "solve_meta.json").write_text(json.dumps(meta, indent=2, default=float))

        if gate["pass"]:
            print("HARD GATE PASSED", flush=True)
            break

        # if swing stuck low, bump pump / ease catch a bit
        if gate["swing_rate"] < 0.4:
            params, hy, residual_scale = unpack_theta(theta, base_K)
            hy.pump_amp = min(10.0, hy.pump_amp + 0.2)
            hy.catch_cos = float(np.clip(hy.catch_cos - 0.008, 0.72, 0.92))
            hy.catch_rate = float(np.clip(hy.catch_rate + 0.15, 2.5, 10.0))
            theta = pack_theta(params, hy, residual_scale)

    params, hy, residual_scale = unpack_theta(best_theta, base_K)
    export_json(payload(params, hy, residual_scale, p), OUT / cfg.out_name)
    print(
        "DONE best",
        {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass")},
        "rs",
        residual_scale,
        hy.as_dict(),
        flush=True,
    )
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)
    return {"best_gate": best_gate, "plant": p.as_dict(), "elapsed_s": time.time() - t0}


def cfg_from_args(args) -> SolveConfig:
    cfg = SolveConfig(
        m0=args.m0,
        m1=args.m1,
        m2=args.m2,
        L1=args.L1,
        L2=args.L2,
        b_cart=args.b_cart,
        b1=args.b1,
        b2=args.b2,
        mu_cart=args.mu_cart,
        mu1=args.mu1,
        mu2=args.mu2,
        seed=args.seed,
        rounds=args.rounds,
        residual_scale=args.residual_scale,
        export_html=args.export_html,
        out_name=args.out_name,
    )
    if args.config:
        d = json.loads(Path(args.config).read_text())
        for k, v in d.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    if args.quick:
        cfg.rounds = 3
        cfg.hybrid_search = 16
        cfg.hybrid_trials = 6
        cfg.collect_episodes = 10
        cfg.collect_seconds = 2.0
        cfg.pop = 10
        cfg.gens_balance = 6
        cfg.gens_swing = 8
        cfg.eps_balance = 3
        cfg.eps_swing = 3
        cfg.gate_trials = 10
        cfg.gp_max_points = 400
    return cfg


def main():
    ap = argparse.ArgumentParser(description="Parametric cart-double-pendulum solver")
    ap.add_argument("--m0", type=float, default=1.0)
    ap.add_argument("--m1", type=float, default=0.9)
    ap.add_argument("--m2", type=float, default=0.5)
    ap.add_argument("--L1", type=float, default=0.9)
    ap.add_argument("--L2", type=float, default=0.6)
    ap.add_argument("--b-cart", dest="b_cart", type=float, default=0.05)
    ap.add_argument("--b1", type=float, default=0.01)
    ap.add_argument("--b2", type=float, default=0.01)
    ap.add_argument("--mu-cart", dest="mu_cart", type=float, default=0.0)
    ap.add_argument("--mu1", type=float, default=0.0)
    ap.add_argument("--mu2", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--residual-scale", type=float, default=0.28)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--config", type=str, default="")
    ap.add_argument("--export-html", type=str, default="../cart_pendulum_demo.html")
    ap.add_argument("--out-name", type=str, default="policy_solved.json")
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    solve(cfg)


if __name__ == "__main__":
    main()
