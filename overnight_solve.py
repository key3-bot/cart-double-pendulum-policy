#!/usr/bin/env python3
"""Overnight multi-strategy cart-double-pendulum solver.

Free to experiment until hard gate passes:
  - hybrid energy pump + LQR catch base
  - dual residual MLPs (swing vs balance), gated by upness
  - elite archive / hall-of-fame population
  - CMA-ish GA + finite-difference balance polish
  - varied hang / side / near-upright starts
  - hard gate: hang->hold>=2s in 10s, then nudges (>=80%/80%)

Usage:
  python3 -u overnight_solve.py --rounds 40 --seed 21
  python3 -u overnight_solve.py --quick
"""
from __future__ import annotations

import argparse
import json
import math
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from controllers import HybridConfig, MLP, default_hybrid, hybrid_act
from plant import (
    FEATURE_SCALE,
    FIXED_PLANT,
    Plant,
    hang_state,
    near_upright_state,
    plant_from_dict,
    step,
    wrap,
)
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
# Slightly wider, not deeper — better for ES + residual force
SWING_CFG = [6, 64, 64, 1]
BAL_CFG = [6, 64, 64, 1]


@dataclass
class OvernightConfig:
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
    dt: float = 1.0 / 60.0
    substeps: int = 2
    seed: int = 21
    rounds: int = 40
    pop: int = 20
    gens_hybrid: int = 24
    gens_swing: int = 12
    gens_balance: int = 10
    eps_score: int = 5
    gate_trials: int = 16
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0
    gate_swing: float = 0.80
    gate_nudge: float = 0.80
    elite_max: int = 24
    grad_steps: int = 12
    export_html: str = "../cart_pendulum_demo.html"
    out_name: str = "policy_overnight.json"


def make_plant(cfg: OvernightConfig) -> Plant:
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
    return 0.5 * (math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2]))))


def step_ctrl(p: Plant, state, u, dt, substeps):
    h = dt / substeps
    s = np.asarray(state, dtype=np.float64).copy()
    for _ in range(substeps):
        s = step(p, s, u, h)
    return s


def features(state) -> np.ndarray:
    # match demo feature layout used by controllers.state_to_features
    from plant import state_to_features

    return state_to_features(state, FEATURE_SCALE)


@dataclass
class DualPolicy:
    """Hybrid + gated swing/balance residual MLPs."""

    hy: HybridConfig
    swing_params: np.ndarray
    bal_params: np.ndarray
    swing_scale: float = 0.22
    bal_scale: float = 0.35
    gate_lo: float = 0.35  # below: mostly swing net
    gate_hi: float = 0.75  # above: mostly balance net

    def copy(self) -> "DualPolicy":
        return DualPolicy(
            hy=HybridConfig(
                K=self.hy.K,
                pump_amp=self.hy.pump_amp,
                E_margin=self.hy.E_margin,
                catch_cos=self.hy.catch_cos,
                catch_rate=self.hy.catch_rate,
            ),
            swing_params=np.asarray(self.swing_params, dtype=np.float64).copy(),
            bal_params=np.asarray(self.bal_params, dtype=np.float64).copy(),
            swing_scale=float(self.swing_scale),
            bal_scale=float(self.bal_scale),
            gate_lo=float(self.gate_lo),
            gate_hi=float(self.gate_hi),
        )

    def act(self, state, p: Plant) -> float:
        base = hybrid_act(state, self.hy, p)
        feats = features(state)
        swing_nn = p.u_max * math.tanh(MLP(SWING_CFG, params=self.swing_params).forward(feats))
        bal_nn = p.u_max * math.tanh(MLP(BAL_CFG, params=self.bal_params).forward(feats))
        up = upness(state)
        # smooth gate
        if up <= self.gate_lo:
            w_bal = 0.0
        elif up >= self.gate_hi:
            w_bal = 1.0
        else:
            w_bal = (up - self.gate_lo) / max(1e-6, self.gate_hi - self.gate_lo)
        resid = (1.0 - w_bal) * self.swing_scale * swing_nn + w_bal * self.bal_scale * bal_nn
        u = base + resid
        return float(np.clip(u, -p.u_max, p.u_max))

    def payload(self, p: Plant) -> dict:
        # Export in a form the existing HTML can partially use:
        # single residual net = balance net (dominant near upright), hybrid included.
        # Full dual policy also stored under dual_policy for Python reload.
        return {
            "cfg": BAL_CFG,
            "residual_scale": float(self.bal_scale),
            "params": [float(x) for x in np.asarray(self.bal_params).ravel()],
            "plant": p.as_dict(),
            "hybrid": self.hy.as_dict(),
            "feature_scale": [float(x) for x in FEATURE_SCALE],
            "dual_policy": {
                "swing_cfg": SWING_CFG,
                "bal_cfg": BAL_CFG,
                "swing_params": [float(x) for x in np.asarray(self.swing_params).ravel()],
                "bal_params": [float(x) for x in np.asarray(self.bal_params).ravel()],
                "swing_scale": float(self.swing_scale),
                "bal_scale": float(self.bal_scale),
                "gate_lo": float(self.gate_lo),
                "gate_hi": float(self.gate_hi),
                "hybrid": self.hy.as_dict(),
            },
            "kind": "dual_gated_residual",
        }


def pack_vector(pol: DualPolicy) -> np.ndarray:
    hv = np.array(
        [
            pol.hy.pump_amp,
            pol.hy.E_margin,
            pol.hy.catch_cos,
            pol.hy.catch_rate,
            pol.swing_scale,
            pol.bal_scale,
            pol.gate_lo,
            pol.gate_hi,
        ],
        dtype=np.float64,
    )
    return np.concatenate(
        [
            np.asarray(pol.swing_params, dtype=np.float64).ravel(),
            np.asarray(pol.bal_params, dtype=np.float64).ravel(),
            hv,
        ]
    )


def unpack_vector(vec: np.ndarray, base_K, swing_n: int, bal_n: int) -> DualPolicy:
    vec = np.asarray(vec, dtype=np.float64).ravel()
    s = vec[:swing_n]
    b = vec[swing_n : swing_n + bal_n]
    hv = vec[swing_n + bal_n :]
    hy = HybridConfig(
        K=base_K,
        pump_amp=float(np.clip(hv[0], 1.5, 10.0)),
        E_margin=float(np.clip(hv[1], 0.02, 0.55)),
        catch_cos=float(np.clip(hv[2], 0.70, 0.95)),
        catch_rate=float(np.clip(hv[3], 2.5, 12.0)),
    )
    return DualPolicy(
        hy=hy,
        swing_params=s,
        bal_params=b,
        swing_scale=float(np.clip(hv[4], 0.05, 0.7)),
        bal_scale=float(np.clip(hv[5], 0.05, 0.8)),
        gate_lo=float(np.clip(hv[6], 0.15, 0.55)),
        gate_hi=float(np.clip(max(hv[7], hv[6] + 0.15), 0.45, 0.92)),
    )


def varied_start(rng: np.random.Generator, kind: str):
    if kind == "hang":
        s = hang_state(rng)
        s[1] += rng.uniform(-0.25, 0.25)
        s[2] += rng.uniform(-0.25, 0.25)
        return s
    if kind == "side":
        s = hang_state(rng)
        s[1] = rng.uniform(-2.2, 2.2)
        s[2] = rng.uniform(-2.2, 2.2)
        s[4] = rng.uniform(-1.5, 1.5)
        s[5] = rng.uniform(-1.5, 1.5)
        return s
    if kind == "near":
        return near_upright_state(rng, scale=float(rng.uniform(0.15, 1.2)))
    if kind == "drop":
        s = near_upright_state(rng, scale=0.2)
        s[4] += rng.uniform(-2.5, 2.5)
        s[5] += rng.uniform(-2.5, 2.5)
        return s
    return hang_state(rng)


def hard_gate(pol: DualPolicy, p: Plant, cfg: OvernightConfig, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    ok = 0
    times = []
    peaks = []
    nudge_ok = nudge_n = 0
    need = int(cfg.gate_hold_s / cfg.dt)
    for i in range(cfg.gate_trials):
        # mostly hang, some side starts for robustness
        state = varied_start(rng, "hang" if i % 5 else "side")
        hold = 0
        success = False
        bal_t = None
        peak = -1.0
        for t in range(int(cfg.gate_max_s / cfg.dt)):
            u = pol.act(state, p)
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
                    u = pol.act(s2, p)
                    s2 = step_ctrl(p, s2, u, cfg.dt, cfg.substeps)
                    if t > int(0.4 / cfg.dt) and upright(s2, 0.75, 5.0):
                        rec = True
                    if upness(s2) < 0 and t > int(0.5 / cfg.dt):
                        fell = True
                        break
                nudge_n += 1
                if upright(s2, 0.8, 4.0) and rec and not fell:
                    nudge_ok += 1
    swing = ok / cfg.gate_trials
    nudge = (nudge_ok / nudge_n) if nudge_n else 0.0
    summary = {
        "swing_rate": swing,
        "swing_ok": ok,
        "swing_n": cfg.gate_trials,
        "nudge_rate": nudge,
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": swing >= cfg.gate_swing and nudge >= cfg.gate_nudge and nudge_n > 0,
    }
    bt = f"{summary['balance_time_mean_s']:.2f}s" if summary["balance_time_mean_s"] is not None else "-"
    print(
        f"  GATE swing {ok}/{cfg.gate_trials} ({100*swing:.1f}%) t_bal={bt} "
        f"nudge {nudge_ok}/{nudge_n} ({100*nudge:.1f}%) peak={summary['peak_mean']:.3f} "
        f"PASS={summary['pass']}",
        flush=True,
    )
    return summary


def score_policy(pol: DualPolicy, p: Plant, cfg: OvernightConfig, rng: np.random.Generator, mode: str) -> float:
    need = int(cfg.gate_hold_s / cfg.dt)
    total = 0.0
    n = cfg.eps_score
    for i in range(n):
        if mode == "swing":
            kind = ["hang", "hang", "side", "hang", "side"][i % 5]
            state = varied_start(rng, kind)
            horizon = cfg.gate_max_s
        elif mode == "balance":
            kind = ["near", "near", "drop", "near", "drop"][i % 5]
            state = varied_start(rng, kind)
            horizon = 7.0
        else:
            kind = ["hang", "near", "side", "drop", "hang"][i % 5]
            state = varied_start(rng, kind)
            horizon = cfg.gate_max_s

        hold = 0
        success = False
        bal_t = None
        peak = -1.0
        first = None
        score = 0.0
        for t in range(int(horizon / cfg.dt)):
            u = pol.act(state, p)
            state = step_ctrl(p, state, u, cfg.dt, cfg.substeps)
            up = upness(state)
            peak = max(peak, up)
            score += 1.8 * up
            score -= 0.12 * float(state[0]) ** 2
            score -= 0.012 * (float(state[3]) ** 2 + float(state[4]) ** 2 + float(state[5]) ** 2)
            if upright(state, 0.82, 4.0):
                if first is None:
                    first = t * cfg.dt
                hold += 1
                score += 1.5
                if hold >= need:
                    success = True
                    bal_t = t * cfg.dt
                    if mode == "swing":
                        break
            else:
                hold = 0
            if abs(float(state[0])) > p.x_limit * 0.98:
                score -= 40
                break

        if success:
            score += 280.0
            if bal_t is not None:
                score += 100.0 * max(0.0, 1.0 - bal_t / cfg.gate_max_s)
            # nudge probes on success or balance mode
            if mode in ("balance", "mixed", "swing"):
                nok = nn = 0
                for imp in [
                    (1.2, 0, 0),
                    (-1.2, 0, 0),
                    (0, 2.0, 0),
                    (0, -2.0, 0),
                    (0, 0, 2.0),
                    (0.8, 1.2, 1.2),
                    (2.0, 0.4, 0.4),
                ]:
                    s2 = state.copy()
                    s2[3] += imp[0]
                    s2[4] += imp[1]
                    s2[5] += imp[2]
                    rec = False
                    fell = False
                    for tt in range(int(3.0 / cfg.dt)):
                        u = pol.act(s2, p)
                        s2 = step_ctrl(p, s2, u, cfg.dt, cfg.substeps)
                        if tt > int(0.35 / cfg.dt) and upright(s2, 0.75, 5.0):
                            rec = True
                        if upness(s2) < 0 and tt > int(0.45 / cfg.dt):
                            fell = True
                            break
                    nn += 1
                    if upright(s2, 0.8, 4.0) and rec and not fell:
                        nok += 1
                score += 150.0 * (nok / max(1, nn))
        else:
            score += 90.0 * max(peak, 0.0)
            if peak > 0.85:
                score += 50.0 * (peak - 0.85) / 0.15
            if first is not None:
                score += 40.0
            score -= 35.0
        total += score
    return total / max(1, n)


def mutate(pol: DualPolicy, rng: np.random.Generator, sigma_nn: float, sigma_hy: float, freeze_hy: bool) -> DualPolicy:
    q = pol.copy()
    q.swing_params = q.swing_params + rng.normal(0.0, sigma_nn, size=q.swing_params.shape)
    q.bal_params = q.bal_params + rng.normal(0.0, sigma_nn, size=q.bal_params.shape)
    if not freeze_hy:
        q.hy.pump_amp = float(np.clip(q.hy.pump_amp + rng.normal(0, sigma_hy * 2.5), 1.5, 10.0))
        q.hy.E_margin = float(np.clip(q.hy.E_margin + rng.normal(0, sigma_hy * 0.4), 0.02, 0.55))
        q.hy.catch_cos = float(np.clip(q.hy.catch_cos + rng.normal(0, sigma_hy * 0.25), 0.70, 0.95))
        q.hy.catch_rate = float(np.clip(q.hy.catch_rate + rng.normal(0, sigma_hy * 2.0), 2.5, 12.0))
    q.swing_scale = float(np.clip(q.swing_scale + rng.normal(0, 0.04), 0.05, 0.7))
    q.bal_scale = float(np.clip(q.bal_scale + rng.normal(0, 0.05), 0.05, 0.8))
    q.gate_lo = float(np.clip(q.gate_lo + rng.normal(0, 0.03), 0.15, 0.55))
    q.gate_hi = float(np.clip(q.gate_hi + rng.normal(0, 0.03), max(0.45, q.gate_lo + 0.15), 0.92))
    return q


def ga_round(
    seed_pol: DualPolicy,
    p: Plant,
    cfg: OvernightConfig,
    mode: str,
    gens: int,
    tag: str,
    freeze_hy: bool,
    elites: list[DualPolicy],
) -> DualPolicy:
    rng = np.random.default_rng(cfg.seed + abs(hash(tag)) % 100000)
    pop: list[DualPolicy] = [seed_pol.copy()]
    # inject elites
    for e in elites[: min(6, len(elites))]:
        pop.append(e.copy())
    while len(pop) < cfg.pop:
        pop.append(mutate(seed_pol, rng, sigma_nn=0.07, sigma_hy=0.08, freeze_hy=freeze_hy))

    best = seed_pol.copy()
    best_s = -1e18
    sigma = 0.07
    t0 = time.time()
    print(f"[GA:{tag}] mode={mode} gens={gens} pop={cfg.pop} freeze_hy={freeze_hy}", flush=True)
    for g in range(gens):
        scored = []
        for cand in pop:
            s = score_policy(cand, p, cfg, rng, mode=mode)
            scored.append((s, cand))
            if s > best_s:
                best_s = s
                best = cand.copy()
        scored.sort(key=lambda x: x[0], reverse=True)
        elite_n = max(3, int(cfg.pop * 0.25))
        survivors = [c.copy() for _, c in scored[:elite_n]]
        # also keep best
        survivors[0] = best.copy()
        new_pop = survivors.copy()
        while len(new_pop) < cfg.pop:
            parent = survivors[int(rng.integers(0, len(survivors)))]
            # occasional crossover of NN params between two elites
            if rng.random() < 0.35 and len(survivors) >= 2:
                other = survivors[int(rng.integers(0, len(survivors)))]
                child = parent.copy()
                mask = rng.random(child.swing_params.shape) < 0.5
                child.swing_params = np.where(mask, parent.swing_params, other.swing_params)
                maskb = rng.random(child.bal_params.shape) < 0.5
                child.bal_params = np.where(maskb, parent.bal_params, other.bal_params)
                parent = child
            new_pop.append(mutate(parent, rng, sigma_nn=sigma, sigma_hy=0.07, freeze_hy=freeze_hy))
        pop = new_pop
        sigma = max(0.015, sigma * 0.97)
        print(
            f"[GA:{tag}] gen {g+1:03d}/{gens} best={scored[0][0]:8.2f} global={best_s:8.2f} t={time.time()-t0:5.1f}s",
            flush=True,
        )
    return best


def fd_balance_polish(pol: DualPolicy, p: Plant, cfg: OvernightConfig, seed: int) -> DualPolicy:
    """Finite-difference polish on balance net + bal_scale only."""
    rng = np.random.default_rng(seed)
    q = pol.copy()
    eps = 0.012
    lr = 0.08
    print(f"[FD] balance polish steps={cfg.grad_steps}", flush=True)
    for step_i in range(cfg.grad_steps):
        base = score_policy(q, p, cfg, rng, mode="balance")
        # random coordinate subset
        idx = rng.choice(q.bal_params.size, size=min(64, q.bal_params.size), replace=False)
        grad = np.zeros_like(q.bal_params)
        for j in idx:
            qp = q.copy()
            qp.bal_params = qp.bal_params.copy()
            qp.bal_params[j] += eps
            sp = score_policy(qp, p, cfg, rng, mode="balance")
            grad[j] = (sp - base) / eps
        nrm = float(np.linalg.norm(grad)) + 1e-8
        q.bal_params = q.bal_params + lr * grad / nrm
        # scale step
        qp = q.copy()
        qp.bal_scale = float(np.clip(q.bal_scale + eps, 0.05, 0.8))
        sp = score_policy(qp, p, cfg, rng, mode="balance")
        gscale = (sp - base) / eps
        q.bal_scale = float(np.clip(q.bal_scale + 0.05 * np.sign(gscale), 0.05, 0.8))
        lr *= 0.95
        if (step_i + 1) % 4 == 0 or step_i == 0:
            print(f"[FD] step {step_i+1}/{cfg.grad_steps} score={base:.2f}", flush=True)
    return q


def gate_key(g: dict):
    return (
        1.0 if g.get("pass") else 0.0,
        float(g.get("swing_rate") or 0.0),
        float(g.get("nudge_rate") or 0.0),
        float(g.get("peak_mean") or 0.0),
    )


def save_best(pol: DualPolicy, p: Plant, gate: dict, cfg: OvernightConfig, label: str):
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    pl = pol.payload(p)
    pl["gate"] = gate
    export_json(pl, OUT / cfg.out_name)
    export_json(pl, OUT / f"policy_overnight_{label}.json")
    np.save(CKPT / "best_swing_params_overnight.npy", pol.swing_params)
    np.save(CKPT / "best_bal_params_overnight.npy", pol.bal_params)
    np.save(CKPT / "best_params_solved.npy", pol.bal_params)  # warm for other trainers
    html = Path(cfg.export_html)
    if not html.is_absolute():
        html = (ROOT / html).resolve()
    try:
        patch_html(html, pl, html.with_name("cart_pendulum_demo_solved.html"))
        # only overwrite live demo if this is a true overall improvement caller decides
        patch_html(html, pl, html)
        if gate.get("pass"):
            patch_html(html, pl, html.with_name("cart_pendulum_demo_new.html"))
        print("deployed HTML", html, flush=True)
    except Exception as e:
        print("html err", e, flush=True)


def load_seed_policy(p: Plant, cfg: OvernightConfig, rng: np.random.Generator) -> DualPolicy:
    hy = default_hybrid(p)
    swing = MLP.random_params(SWING_CFG, rng) * 0.08
    bal = MLP.random_params(BAL_CFG, rng) * 0.08

    # warm from best known single-net policies if shapes match BAL_CFG or transfer by reinit
    cands = [
        OUT / "policy_best_first_run.json",
        OUT / "policy_solved_r3.json",
        OUT / "policy_solved.json",
        OUT / "policy_overnight.json",
    ]
    for path in cands:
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
            dual = d.get("dual_policy")
            if dual and len(dual.get("swing_params") or []) == MLP.param_count(SWING_CFG):
                swing = np.asarray(dual["swing_params"], dtype=np.float64)
                bal = np.asarray(dual["bal_params"], dtype=np.float64)
                print("warm dual from", path, flush=True)
                return DualPolicy(
                    hy=hy,
                    swing_params=swing,
                    bal_params=bal,
                    swing_scale=float(dual.get("swing_scale", 0.22)),
                    bal_scale=float(dual.get("bal_scale", d.get("residual_scale", 0.3))),
                    gate_lo=float(dual.get("gate_lo", 0.35)),
                    gate_hi=float(dual.get("gate_hi", 0.75)),
                )
            params = np.asarray(d.get("params") or [], dtype=np.float64)
            if params.size == MLP.param_count(BAL_CFG):
                bal = params
                print("warm bal net from", path, flush=True)
            elif params.size == MLP.param_count([6, 48, 48, 24, 1]):
                # old net — keep hybrid, random nets
                print("warm hybrid only from", path, "(old cfg)", flush=True)
            rs = float(d.get("residual_scale", 0.28))
            return DualPolicy(hy=hy, swing_params=swing, bal_params=bal, swing_scale=rs * 0.8, bal_scale=rs)
        except Exception as e:
            print("seed load skip", path, e, flush=True)
    return DualPolicy(hy=hy, swing_params=swing, bal_params=bal)


def tune_hybrid_only(p: Plant, cfg: OvernightConfig, base: DualPolicy) -> DualPolicy:
    rng = np.random.default_rng(cfg.seed + 3)
    best = base.copy()
    best_s = score_policy(best, p, cfg, rng, mode="swing")
    print(f"[hybrid] seed score={best_s:.2f}", flush=True)
    seeds = [
        (3.5, 0.12, 0.82, 5.0),
        (4.5, 0.10, 0.80, 7.0),
        (5.5, 0.15, 0.78, 8.0),
        (6.5, 0.18, 0.76, 9.0),
        (3.8, 0.08, 0.85, 6.0),
        (7.5, 0.22, 0.74, 8.5),
        (3.55, 0.10, 0.79, 9.2),
    ]
    cands = [base.copy()]
    for pump, em, cc, cr in seeds:
        q = base.copy()
        q.hy = HybridConfig(K=base.hy.K, pump_amp=pump, E_margin=em, catch_cos=cc, catch_rate=cr)
        cands.append(q)
    for _ in range(cfg.gens_hybrid):
        q = base.copy()
        q.hy.pump_amp = float(rng.uniform(2.0, 9.0))
        q.hy.E_margin = float(rng.uniform(0.04, 0.35))
        q.hy.catch_cos = float(rng.uniform(0.72, 0.90))
        q.hy.catch_rate = float(rng.uniform(3.0, 11.0))
        # zero residual for pure hybrid compare occasionally
        if rng.random() < 0.4:
            q.swing_scale = 0.05
            q.bal_scale = 0.05
        cands.append(q)
    for i, q in enumerate(cands):
        s = score_policy(q, p, cfg, rng, mode="swing")
        if s > best_s:
            best_s = s
            best = q.copy()
            print(
                f"[hybrid] cand {i:03d} score={s:.1f} pump={q.hy.pump_amp:.2f} "
                f"Em={q.hy.E_margin:.3f} cc={q.hy.catch_cos:.3f} cr={q.hy.catch_rate:.2f}",
                flush=True,
            )
    return best


def run(cfg: OvernightConfig) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    p = make_plant(cfg)
    rng = np.random.default_rng(cfg.seed)
    t0 = time.time()
    print("OVERNIGHT PLANT", p.as_dict(), flush=True)
    print("OVERNIGHT CFG", asdict(cfg), flush=True)

    pol = load_seed_policy(p, cfg, rng)
    print("seed hybrid", pol.hy.as_dict(), flush=True)

    # hybrid tune
    pol = tune_hybrid_only(p, cfg, pol)
    print("Baseline gate...", flush=True)
    best_gate = hard_gate(pol, p, cfg, seed=cfg.seed + 999)
    best_pol = pol.copy()
    elites: list[DualPolicy] = [best_pol.copy()]
    history = []

    def consider(g, q, label):
        nonlocal best_gate, best_pol, elites
        if gate_key(g) > gate_key(best_gate) or g.get("pass"):
            best_gate = dict(g)
            best_pol = q.copy()
            elites.insert(0, q.copy())
            # unique-ish truncate
            elites = elites[: cfg.elite_max]
            save_best(q, p, g, cfg, label)
            print("NEW BEST", label, {k: g.get(k) for k in ("swing_rate", "nudge_rate", "pass", "peak_mean")}, flush=True)
            return True
        # still keep decent elites
        if float(g.get("swing_rate") or 0) >= 0.35:
            elites.append(q.copy())
            elites = elites[: cfg.elite_max]
        return False

    consider(best_gate, pol, "baseline")

    for rnd in range(cfg.rounds):
        print(f"===== OVERNIGHT ROUND {rnd+1}/{cfg.rounds} =====", flush=True)
        pol = best_pol.copy()
        freeze = (best_gate.get("swing_rate") or 0) >= 0.45

        # balance first if nudge weak or mid/late
        if rnd % 2 == 0 or (best_gate.get("nudge_rate") or 0) < 0.8:
            pol = ga_round(
                pol, p, cfg, mode="balance", gens=cfg.gens_balance, tag=f"bal{rnd+1}", freeze_hy=freeze, elites=elites
            )
            pol = fd_balance_polish(pol, p, cfg, seed=cfg.seed + 100 + rnd)

        pol = ga_round(
            pol, p, cfg, mode="swing", gens=cfg.gens_swing, tag=f"sw{rnd+1}", freeze_hy=freeze, elites=elites
        )
        # mixed polish gen
        pol = ga_round(
            pol,
            p,
            cfg,
            mode="mixed",
            gens=max(4, cfg.gens_swing // 3),
            tag=f"mx{rnd+1}",
            freeze_hy=True,
            elites=elites,
        )

        print("Hard gate...", flush=True)
        g = hard_gate(pol, p, cfg, seed=cfg.seed + 2000 + rnd)
        # reval best with fresh seed
        gb = hard_gate(best_pol, p, cfg, seed=cfg.seed + 3000 + rnd)
        if gate_key(gb) > gate_key(best_gate):
            consider(gb, best_pol, f"reval{rnd+1}")
        improved = consider(g, pol, f"r{rnd+1}")
        if not improved:
            pol = best_pol.copy()

        # local residual scale search on best
        q = best_pol.copy()
        best_local = q.copy()
        best_local_g = best_gate
        for ss in [q.swing_scale, 0.12, 0.18, 0.25, 0.32]:
            for bs in [q.bal_scale, 0.18, 0.28, 0.38, 0.48]:
                qq = q.copy()
                qq.swing_scale = float(ss)
                qq.bal_scale = float(bs)
                # cheap score then occasional gate
                sc = score_policy(qq, p, cfg, np.random.default_rng(cfg.seed + rnd + int(ss * 100)), mode="mixed")
                if sc > score_policy(best_local, p, cfg, np.random.default_rng(1), mode="mixed"):
                    best_local = qq
        print("scale refine gate...", flush=True)
        gl = hard_gate(best_local, p, cfg, seed=cfg.seed + 4000 + rnd)
        consider(gl, best_local, f"scale{rnd+1}")

        history.append(
            {
                "round": rnd + 1,
                "gate": {k: g.get(k) for k in ("swing_rate", "nudge_rate", "pass", "peak_mean", "balance_time_mean_s")},
                "best": {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass", "peak_mean")},
                "elapsed_s": time.time() - t0,
                "elites": len(elites),
            }
        )
        meta = {
            "plant": p.as_dict(),
            "cfg": asdict(cfg),
            "best_gate": best_gate,
            "best_hybrid": best_pol.hy.as_dict(),
            "best_scales": {
                "swing_scale": best_pol.swing_scale,
                "bal_scale": best_pol.bal_scale,
                "gate_lo": best_pol.gate_lo,
                "gate_hi": best_pol.gate_hi,
            },
            "history": history,
            "elapsed_s": time.time() - t0,
        }
        (OUT / "overnight_meta.json").write_text(json.dumps(meta, indent=2, default=float))

        if best_gate.get("pass"):
            print("HARD GATE PASSED", flush=True)
            break

        # if stuck, gently explore hybrid around best
        if (not freeze) and (best_gate.get("swing_rate") or 0) < 0.5 and rnd % 3 == 2:
            q = best_pol.copy()
            q.hy.pump_amp = float(np.clip(q.hy.pump_amp + rng.uniform(-0.4, 0.6), 1.5, 10))
            q.hy.catch_cos = float(np.clip(q.hy.catch_cos + rng.uniform(-0.03, 0.02), 0.72, 0.92))
            q.hy.catch_rate = float(np.clip(q.hy.catch_rate + rng.uniform(-0.5, 1.0), 3.0, 12))
            best_pol = q

    save_best(best_pol, p, best_gate, cfg, "final")
    print("DONE best", {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass")}, flush=True)
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)
    return {"best_gate": best_gate, "elapsed_s": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--m1", type=float, default=0.9)
    ap.add_argument("--m2", type=float, default=0.5)
    ap.add_argument("--L1", type=float, default=0.9)
    ap.add_argument("--L2", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=21)
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--export-html", type=str, default="../cart_pendulum_demo.html")
    args = ap.parse_args()
    cfg = OvernightConfig(
        m1=args.m1,
        m2=args.m2,
        L1=args.L1,
        L2=args.L2,
        seed=args.seed,
        rounds=args.rounds,
        export_html=args.export_html,
    )
    if args.quick:
        cfg.rounds = 2
        cfg.pop = 8
        cfg.gens_hybrid = 8
        cfg.gens_swing = 4
        cfg.gens_balance = 3
        cfg.eps_score = 3
        cfg.gate_trials = 8
        cfg.grad_steps = 3
    try:
        run(cfg)
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
