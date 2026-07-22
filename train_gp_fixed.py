#!/usr/bin/env python3
"""GP-Dyna trainer on a SINGLE fixed plant (no domain randomization).

Target plant (user-specified):
  m1=0.9, L1=0.9, m2=0.5, L2=0.6  (m0=1.0)

Objective is gate-aligned:
  swing up from hang, hold upright >=2s within 10s, then survive nudges.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from collect_data import random_start
from controllers import HybridConfig, MLP, default_hybrid, hybrid_act, policy_act
from gp_model import GPConfig, MultiOutputGP, evaluate_gp_one_step, transitions_from_rollout
from plant import FEATURE_SCALE, Plant, hang_state, near_upright_state, step, wrap
from train import export_json, patch_html

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out"
CKPT = ROOT / "checkpoints"
DATA = ROOT / "data"
CFG_SIZES = [6, 48, 48, 24, 1]

# User-locked plant
FIXED_PLANT = Plant(m0=1.0, m1=0.9, m2=0.5, L1=0.9, L2=0.6)


@dataclass
class Cfg:
    dt: float = 1.0 / 60.0
    substeps: int = 2
    seed: int = 11
    residual_scale: float = 0.40
    max_rounds: int = 24
    init_episodes: int = 40
    refresh_episodes: int = 14
    collect_seconds: float = 3.5
    gp_max_points: int = 650
    gp_lengthscale: float = 0.7
    ga_pop: int = 18
    ga_gens_gp: int = 12
    ga_gens_real: int = 8
    ga_eps_gp: int = 4
    ga_eps_real: int = 5
    sigma0: float = 0.09
    elite_frac: float = 0.25
    gate_max_s: float = 10.0
    gate_hold_s: float = 2.0
    gate_trials: int = 12
    gate_swing_rate: float = 0.80
    gate_nudge_rate: float = 0.80
    episode_seconds: float = 10.0


def is_upright(state, cos_th=0.85, rate=3.5) -> bool:
    c1 = math.cos(float(wrap(state[1])))
    c2 = math.cos(float(wrap(state[2])))
    return c1 > cos_th and c2 > cos_th and abs(float(state[4])) < rate and abs(float(state[5])) < rate + 0.5


def uprightness(state) -> float:
    return 0.5 * (math.cos(float(wrap(state[1]))) + math.cos(float(wrap(state[2]))))


def make_hybrid(p: Plant, pump=3.4, emargin=0.10, catch_cos=0.82, catch_rate=5.2) -> HybridConfig:
    hy = default_hybrid(p)
    hy.pump_amp = float(pump)
    hy.E_margin = float(emargin)
    hy.catch_cos = float(catch_cos)
    hy.catch_rate = float(catch_rate)
    return hy


def pack_theta(params: np.ndarray, hy: HybridConfig) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(params, dtype=np.float64).ravel(),
            np.array([hy.pump_amp, hy.E_margin, hy.catch_cos, hy.catch_rate], dtype=np.float64),
        ]
    )


def unpack_theta(theta: np.ndarray, p: Plant):
    n = MLP.param_count(CFG_SIZES)
    params = np.asarray(theta[:n], dtype=np.float64)
    hv = np.asarray(theta[n : n + 4], dtype=np.float64)
    pump = float(np.clip(hv[0], 1.5, 7.0))
    em = float(np.clip(hv[1], 0.02, 0.40))
    cc = float(np.clip(hv[2], 0.70, 0.95))
    cr = float(np.clip(hv[3], 2.5, 9.0))
    return params, make_hybrid(p, pump, em, cc, cr)


def run_gate_episode(params, hy, p: Plant, rng, cfg: Cfg, residual_scale: float, stepper=None, with_nudges=True):
    mlp = MLP(CFG_SIZES, params=params)
    h = cfg.dt / cfg.substeps
    state = hang_state(rng)
    hold = 0
    bal_t = None
    first_up = None
    peak = -1.0
    success = False
    steps = int(cfg.gate_max_s / cfg.dt)
    hold_need = int(cfg.gate_hold_s / cfg.dt)

    for t in range(steps):
        u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
        if stepper is None:
            for _ in range(cfg.substeps):
                state = step(p, state, u, h)
        else:
            state = stepper(state, u)
        up = uprightness(state)
        peak = max(peak, up)
        if is_upright(state):
            if first_up is None:
                first_up = t * cfg.dt
            hold += 1
            if hold >= hold_need:
                success = True
                bal_t = t * cfg.dt
                break
        else:
            hold = 0

    nudge_ok = 0
    nudge_n = 0
    if success and with_nudges:
        nudges = [
            (1.2, 0, 0),
            (-1.2, 0, 0),
            (0, 2.0, 0),
            (0, -2.0, 0),
            (0, 0, 2.0),
            (0.7, 1.2, 1.4),
            (2.0, 0.5, 0.4),
        ]
        for imp in nudges:
            s2 = state.copy()
            s2[3] += imp[0]
            s2[4] += imp[1]
            s2[5] += imp[2]
            recovered = False
            fell = False
            for t in range(int(3.0 / cfg.dt)):
                u = policy_act(s2, hy, mlp, residual_scale, p, FEATURE_SCALE)
                if stepper is None:
                    for _ in range(cfg.substeps):
                        s2 = step(p, s2, u, h)
                else:
                    s2 = stepper(s2, u)
                if t > int(0.4 / cfg.dt) and is_upright(s2, cos_th=0.75, rate=5.0):
                    recovered = True
                if uprightness(s2) < 0.0 and t > int(0.5 / cfg.dt):
                    fell = True
                    break
            ok = is_upright(s2, cos_th=0.8, rate=4.0) and recovered and not fell
            nudge_n += 1
            if ok:
                nudge_ok += 1

    score = 0.0
    if success:
        score += 250.0
        score += 100.0 * max(0.0, 1.0 - (bal_t / cfg.gate_max_s))
        if nudge_n:
            score += 80.0 * (nudge_ok / nudge_n)
    else:
        score += 50.0 * max(peak, 0.0)
        if first_up is not None:
            score += 35.0 * max(0.0, 1.0 - first_up / cfg.gate_max_s)
            score += 15.0
        # reward progress toward upright even if incomplete
        score += 20.0 * max(0.0, peak)
        score -= 40.0
    score -= 2.5 * abs(float(state[0]))
    return {
        "score": float(score),
        "success": bool(success),
        "bal_t": bal_t,
        "peak": float(peak),
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
    }


def score_theta(theta, cfg: Cfg, p: Plant, rng, residual_scale, n_eps, stepper=None, with_nudges=True, mix_balance=True) -> float:
    params, hy = unpack_theta(theta, p)
    total = 0.0
    suc = 0
    mlp = MLP(CFG_SIZES, params=params)
    h = cfg.dt / cfg.substeps
    for i in range(n_eps):
        ep_rng = np.random.default_rng(int(rng.integers(0, 2**31 - 1)))
        if mix_balance and (i % 3 == 2):
            # balance-only episode from near upright (helps catch gains)
            state = near_upright_state(ep_rng, scale=float(ep_rng.uniform(0.25, 0.9)))
            sc = 0.0
            hold = 0
            best_hold = 0
            for t in range(int(6.0 / cfg.dt)):
                u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE)
                if stepper is None:
                    for _ in range(cfg.substeps):
                        state = step(p, state, u, h)
                else:
                    state = stepper(state, u)
                up = uprightness(state)
                sc += 1.5 * up
                if is_upright(state, cos_th=0.8, rate=4.0):
                    hold += 1
                    best_hold = max(best_hold, hold)
                    sc += 1.0
                else:
                    hold = 0
                sc -= 0.12 * (float(state[0]) ** 2)
            sc += 0.15 * best_hold
            total += sc
        else:
            r = run_gate_episode(params, hy, p, ep_rng, cfg, residual_scale, stepper=stepper, with_nudges=with_nudges)
            total += r["score"]
            suc += int(r["success"])
    return total / n_eps + 8.0 * (suc / max(1, n_eps))


def ga_optimize(theta0, cfg: Cfg, p: Plant, residual_scale, tag, stepper=None, gens=None, pop=None, n_eps=None, with_nudges=True):
    gens = cfg.ga_gens_gp if gens is None else gens
    pop_n = cfg.ga_pop if pop is None else pop
    n_eps = cfg.ga_eps_gp if n_eps is None else n_eps
    rng = np.random.default_rng(cfg.seed + abs(hash(tag)) % 100000)
    n = MLP.param_count(CFG_SIZES)
    mean = theta0.copy()
    sigma = np.full_like(mean, cfg.sigma0)
    sigma[n:] = np.array([0.30, 0.035, 0.025, 0.30])
    elite_n = max(2, int(pop_n * cfg.elite_frac))
    best = mean.copy()
    best_s = -1e18
    hist = []
    t0 = time.time()
    print(f"[GA:{tag}] pop={pop_n} gens={gens} eps={n_eps}", flush=True)
    for g in range(gens):
        cands = [mean]
        for _ in range(pop_n - 1):
            cands.append(mean + rng.normal(0.0, 1.0, size=mean.size) * sigma)
        scores = []
        pop = []
        for cand in cands:
            params, hy = unpack_theta(cand, p)
            cand = pack_theta(params, hy)
            s = score_theta(cand, cfg, p, rng, residual_scale, n_eps, stepper=stepper, with_nudges=with_nudges)
            pop.append(cand)
            scores.append(s)
            if s > best_s:
                best_s = s
                best = cand.copy()
        order = np.argsort(scores)[::-1]
        elites = [pop[i] for i in order[:elite_n]]
        mean = np.mean(np.stack(elites, axis=0), axis=0)
        mean = 0.7 * mean + 0.3 * best
        sigma *= 0.965
        sigma = np.maximum(sigma, np.concatenate([np.full(n, 0.012), np.array([0.06, 0.008, 0.006, 0.06])]))
        top = scores[order[0]]
        med = float(np.median(scores))
        hist.append(float(top))
        print(
            f"[GA:{tag}] gen {g+1:03d}/{gens} best={top:8.2f} med={med:8.2f} global={best_s:8.2f} t={time.time()-t0:5.1f}s",
            flush=True,
        )
    return best, hist, best_s


def collect_fixed(n_episodes, seconds, cfg: Cfg, p: Plant, theta, residual_scale, seed, explore=3.0):
    rng = np.random.default_rng(seed)
    params, hy = unpack_theta(theta, p)
    mlp = MLP(CFG_SIZES, params=params)
    steps = int(seconds / cfg.dt)
    Xs = []
    Ys = []
    h = cfg.dt / cfg.substeps
    for ep in range(n_episodes):
        state = random_start(rng)
        states = [state.copy()]
        us = []
        for _ in range(steps):
            if rng.random() < 0.35:
                u = hybrid_act(state, hy, p) + float(rng.normal(0, explore))
            else:
                u = policy_act(state, hy, mlp, residual_scale, p, FEATURE_SCALE) + float(rng.normal(0, 0.25 * explore))
            u = float(np.clip(u, -p.u_max, p.u_max))
            for __ in range(cfg.substeps):
                state = step(p, state, u, h)
            us.append(u)
            states.append(state.copy())
        X, Y = transitions_from_rollout(np.asarray(states), np.asarray(us), p)
        Xs.append(X)
        Ys.append(Y)
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"collect ep {ep+1}/{n_episodes} total={sum(x.shape[0] for x in Xs)}", flush=True)
    return np.concatenate(Xs), np.concatenate(Ys)


def append_xy(X, Y, Xn, Yn, max_n=22000):
    if X is None:
        X, Y = Xn, Yn
    else:
        X = np.concatenate([X, Xn])
        Y = np.concatenate([Y, Yn])
    if len(X) > max_n:
        X, Y = X[-max_n:], Y[-max_n:]
    return X, Y


def hard_gate(theta, cfg: Cfg, p: Plant, residual_scale: float) -> dict:
    params, hy = unpack_theta(theta, p)
    rng = np.random.default_rng(cfg.seed + 999)
    swing_ok = 0
    times = []
    nudge_ok = 0
    nudge_n = 0
    peaks = []
    for i in range(cfg.gate_trials):
        r = run_gate_episode(params, hy, p, rng, cfg, residual_scale, stepper=None, with_nudges=True)
        peaks.append(r["peak"])
        if r["success"]:
            swing_ok += 1
            times.append(r["bal_t"])
            nudge_ok += r["nudge_ok"]
            nudge_n += r["nudge_n"]
    summary = {
        "swing_rate": swing_ok / cfg.gate_trials,
        "swing_ok": swing_ok,
        "swing_n": cfg.gate_trials,
        "nudge_rate": (nudge_ok / nudge_n) if nudge_n else 0.0,
        "nudge_ok": nudge_ok,
        "nudge_n": nudge_n,
        "balance_time_mean_s": float(np.mean(times)) if times else None,
        "peak_mean": float(np.mean(peaks)),
        "pass": (swing_ok / cfg.gate_trials >= cfg.gate_swing_rate)
        and ((nudge_ok / max(1, nudge_n) >= cfg.gate_nudge_rate) if nudge_n else False),
        "hybrid": hy.as_dict(),
        "residual_scale": residual_scale,
        "plant": p.as_dict(),
    }
    bt = f"{summary['balance_time_mean_s']:.2f}s" if summary["balance_time_mean_s"] is not None else "-"
    print(
        f"  GATE fixed-plant swing {swing_ok}/{cfg.gate_trials} ({100*summary['swing_rate']:.1f}%) "
        f"t_bal={bt} nudge {nudge_ok}/{nudge_n} ({100*summary['nudge_rate']:.1f}%) "
        f"peak={summary['peak_mean']:.3f} PASS={summary['pass']}",
        flush=True,
    )
    return summary


def policy_payload(params, hy, residual_scale, p: Plant) -> dict:
    return {
        "cfg": CFG_SIZES,
        "residual_scale": residual_scale,
        "params": [float(x) for x in np.asarray(params).ravel()],
        "plant": p.as_dict(),
        "hybrid": hy.as_dict(),
        "feature_scale": [float(x) for x in FEATURE_SCALE],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=24)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--export-html", type=str, default="../cart_pendulum_demo.html")
    ap.add_argument("--out-name", type=str, default="policy_gp_fixed.json")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)

    p = FIXED_PLANT
    cfg = Cfg(seed=args.seed, max_rounds=args.rounds)
    print("FIXED PLANT:", p.as_dict(), flush=True)
    print("Cfg:", asdict(cfg), flush=True)

    rng = np.random.default_rng(cfg.seed)
    # warm start residual if available (shape matches)
    prev = CKPT / "best_params_gp_fixed.npy"
    if not prev.exists():
        prev = CKPT / "best_params.npy"
    if prev.exists():
        params = np.load(prev)
        if params.size != MLP.param_count(CFG_SIZES):
            params = MLP.random_params(CFG_SIZES, rng) * 0.15
            print("param size mismatch; random init", flush=True)
        else:
            print("warm params", prev, flush=True)
    else:
        params = MLP.random_params(CFG_SIZES, rng) * 0.15

    hy = make_hybrid(p)
    print("LQR K =", np.array(hy.K), flush=True)
    theta = pack_theta(params, hy)
    residual_scale = cfg.residual_scale

    print("Baseline gate (hybrid+warm residual)...", flush=True)
    base = hard_gate(theta, cfg, p, residual_scale)

    X = Y = None
    history = []
    best_gate = {"swing_rate": -1.0, "nudge_rate": -1.0, "pass": False}
    best_theta = theta.copy()
    best_res = residual_scale
    t0 = time.time()

    for rnd in range(cfg.max_rounds):
        print(f"===== FIXED ROUND {rnd+1}/{cfg.max_rounds} res={residual_scale:.2f} =====", flush=True)
        n_ep = cfg.init_episodes if rnd == 0 else cfg.refresh_episodes
        Xn, Yn = collect_fixed(
            n_ep,
            cfg.collect_seconds,
            cfg,
            p,
            theta,
            residual_scale,
            cfg.seed + 1000 * rnd,
            explore=3.6 if rnd == 0 else 2.4,
        )
        X, Y = append_xy(X, Y, Xn, Yn)
        np.savez_compressed(DATA / f"fixed_transitions_r{rnd+1}.npz", X=X, Y=Y)
        print(f"dataset={X.shape[0]}", flush=True)

        gp = MultiOutputGP(
            GPConfig(
                lengthscale=cfg.gp_lengthscale,
                signal_var=0.35,
                noise_var=1e-3,
                max_points=cfg.gp_max_points,
                seed=cfg.seed + rnd,
            )
        )
        info = gp.fit(X, Y)
        mae = evaluate_gp_one_step(gp, Xn, Yn, n=min(250, len(Xn)), seed=cfg.seed)
        print("GP", info, "mae", mae["mae_mean"], flush=True)
        gp.save(CKPT / f"gp_fixed_r{rnd+1}.npz")

        def gp_stepper(state, u, _gp=gp, _p=p):
            return _gp.step(state, u, _p)

        # Stage A: GP swing focus (no nudges)
        theta, hist_a, s_a = ga_optimize(
            theta,
            cfg,
            p,
            residual_scale,
            tag=f"gp-swing-r{rnd+1}",
            stepper=gp_stepper,
            gens=cfg.ga_gens_gp,
            pop=cfg.ga_pop,
            n_eps=cfg.ga_eps_gp,
            with_nudges=False,
        )
        # Stage B: real plant gate + nudges
        theta, hist_b, s_b = ga_optimize(
            theta,
            cfg,
            p,
            residual_scale,
            tag=f"real-gate-r{rnd+1}",
            stepper=None,
            gens=cfg.ga_gens_real,
            pop=max(14, cfg.ga_pop - 2),
            n_eps=cfg.ga_eps_real,
            with_nudges=True,
        )

        # residual scale search on real gate score
        cand_scales = sorted(
            set(
                [
                    residual_scale,
                    max(0.15, residual_scale - 0.08),
                    min(0.75, residual_scale + 0.08),
                    0.25,
                    0.35,
                    0.45,
                    0.55,
                ]
            )
        )
        best_local = residual_scale
        best_local_s = -1e18
        for sc in cand_scales:
            s = score_theta(theta, cfg, p, np.random.default_rng(cfg.seed + 17), sc, n_eps=6, stepper=None, with_nudges=True)
            print(f"scale-search {sc:.2f} -> {s:.2f}", flush=True)
            if s > best_local_s:
                best_local_s = s
                best_local = sc
        residual_scale = best_local
        print(f"selected residual_scale={residual_scale:.2f}", flush=True)

        print("Hard gate...", flush=True)
        gate = hard_gate(theta, cfg, p, residual_scale)
        params, hy = unpack_theta(theta, p)
        print(
            f"hybrid knobs pump={hy.pump_amp:.2f} Em={hy.E_margin:.3f} catch_cos={hy.catch_cos:.3f} catch_rate={hy.catch_rate:.2f}",
            flush=True,
        )

        better = gate["swing_rate"] > best_gate.get("swing_rate", -1) or (
            abs(gate["swing_rate"] - best_gate.get("swing_rate", -1)) < 1e-12
            and gate["nudge_rate"] > best_gate.get("nudge_rate", -1)
        )
        if better or gate["pass"]:
            best_gate = gate
            best_theta = theta.copy()
            best_res = residual_scale
            np.save(CKPT / "best_params_gp_fixed.npy", params)
            np.save(CKPT / "best_params.npy", params)
            np.save(CKPT / "best_theta_fixed.npy", best_theta)
            payload = policy_payload(params, hy, residual_scale, p)
            export_json(payload, OUT / args.out_name)
            export_json(payload, OUT / f"policy_gp_fixed_r{rnd+1}.json")
            html = Path(args.export_html)
            if not html.is_absolute():
                html = (ROOT / html).resolve()
            try:
                patch_html(html, payload, html.with_name("cart_pendulum_demo_gp_fixed.html"))
                if gate["pass"]:
                    patch_html(html, payload, html)
                    patch_html(html, payload, html.with_name("cart_pendulum_demo_new.html"))
                    print("DEPLOYED live", html, flush=True)
            except Exception as e:
                print("html patch err", e, flush=True)
            print("saved best", flush=True)

        history.append(
            {
                "round": rnd + 1,
                "dataset_n": int(X.shape[0]),
                "gp_mae_mean": mae["mae_mean"],
                "ga_hist": hist_b,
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
            }
        )
        (OUT / "train_gp_fixed_meta.json").write_text(
            json.dumps(
                {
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
                    "best_hybrid": unpack_theta(best_theta, p)[1].as_dict(),
                    "best_residual_scale": best_res,
                    "baseline_gate": {
                        k: base.get(k) for k in ("swing_rate", "nudge_rate", "pass", "swing_ok", "swing_n")
                    },
                },
                indent=2,
                default=float,
            )
        )

        if gate["pass"]:
            print("HARD GATE PASSED on fixed plant", flush=True)
            break

        # if swing weak, push energy pump and ease residual a bit
        if gate["swing_rate"] < 0.35:
            params, hy = unpack_theta(theta, p)
            hy.pump_amp = min(7.0, hy.pump_amp + 0.25)
            hy.catch_cos = max(0.76, hy.catch_cos - 0.01)
            theta = pack_theta(params, hy)
            if residual_scale > 0.28:
                residual_scale = max(0.28, residual_scale - 0.04)
                print("focus swing: pump up, residual ->", residual_scale, flush=True)

    params, hy = unpack_theta(best_theta, p)
    payload = policy_payload(params, hy, best_res, p)
    export_json(payload, OUT / args.out_name)
    print(
        "done best_gate",
        {k: best_gate.get(k) for k in ("swing_rate", "nudge_rate", "pass")},
        "res",
        best_res,
        "hy",
        hy.as_dict(),
        flush=True,
    )
    print(f"elapsed {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
